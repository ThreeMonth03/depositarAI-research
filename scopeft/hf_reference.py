"""Replay the selected HF adapter under the product scope JSON contract."""

import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from itertools import takewhile
from pathlib import Path
from queue import Empty, Queue
from threading import local

from scope12.evaluate import WARM_QUERY
from scope12.model_io import ScopeTransport
from scopeft.fit import BASE_REVISION, LABELS
from scopeft.merge_served import ADAPTER_SHA256, check_adapter
from scopeft.replay import (
    CONTROLS_SHA256,
    DEV_SHA256,
    PRODUCT_REVISION,
    ReplayTransport,
    classify_turn,
    frozen_dev,
    score_scope,
    timed_turn,
    verify_host,
)
from scopeft.stage_served import BASE_MODEL

REFERENCE_NAME = "ministral-3:hf-r16-reference"
REFERENCE_DEADLINE = 1200
PREFILL_TOKEN_BUDGET = 384


@dataclass
class Completion:
    prompt: str
    payload: dict
    deadline: float
    reply: Future


def load_adapter(snapshot, adapter):
    import bitsandbytes as bnb
    import torch
    from peft import PeftModel
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
    )

    if (snapshot / "revision").read_text().strip() != BASE_REVISION:
        raise ValueError("expected the pinned Ministral BF16 storage snapshot")
    check_adapter(adapter)
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    model, info = AutoModelForCausalLM.from_pretrained(
        snapshot,
        config=AutoConfig.from_pretrained(
            snapshot, local_files_only=True
        ).text_config,
        key_mapping={r"^language_model\.": ""},
        dtype=torch.float32,
        device_map={"": "cpu"},
        attn_implementation="eager",
        use_kernels=False,
        local_files_only=True,
        output_loading_info=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float32,
        ),
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError("HF did not load all text weights")
    with torch.no_grad():
        for name, layer in list(model.named_modules()):
            if isinstance(layer, bnb.nn.Linear4bit):
                # Cache the NF4-dequantized FP32 coefficients on CPUs without
                # a native four-bit kernel. PEFT still applies the LoRA branch.
                weights = bnb.functional.dequantize_4bit(
                    layer.weight.data, layer.weight.quant_state
                ).reshape(layer.out_features, layer.in_features)
                dense = torch.nn.Linear(
                    layer.in_features,
                    layer.out_features,
                    bias=layer.bias is not None,
                    device="meta",
                    dtype=torch.float32,
                )
                dense.weight = torch.nn.Parameter(weights.float())
                if layer.bias is not None:
                    dense.bias = layer.bias
                model.set_submodule(name, dense)
    del layer
    return PeftModel.from_pretrained(model, adapter).eval()


def tokenizer_data(tokenizer):
    from lmformatenforcer import TokenEnforcerTokenizerData

    special = set(tokenizer.all_special_ids)
    zero = tokenizer.encode("0", add_special_tokens=False)[-1]
    regular = []
    for token_id in range(len(tokenizer)):
        if token_id in special:
            continue
        text = tokenizer.decode([zero, token_id])[1:]
        regular.append((token_id, text, text != tokenizer.decode([token_id])))

    def decode(tokens):
        return tokenizer.decode(tokens).rstrip("\ufffd")

    return TokenEnforcerTokenizerData(
        regular, decode, tokenizer.eos_token_id, False, len(tokenizer)
    )


class HFTransport(ReplayTransport):
    """Render via isolated Ollama and complete via Transformers/PEFT."""

    def __init__(self, origin, snapshot, model):
        from transformers import AutoTokenizer

        super().__init__(origin)
        self.renderer = ScopeTransport(origin)
        self.tokenizer = AutoTokenizer.from_pretrained(
            snapshot, local_files_only=True, fix_mistral_regex=True
        )
        self.tokens = tokenizer_data(self.tokenizer)
        self.model = model
        self.prefixes = {}
        self.pending = None
        self._turn_state = local()

    @property
    def timed_out(self):
        return getattr(self._turn_state, "timed_out", False)

    @timed_out.setter
    def timed_out(self, value):
        self._turn_state.timed_out = value

    def render(self, request, payload, timeout):
        from dataclasses import replace

        render_payload = {
            **payload,
            "model": BASE_MODEL,
            "_debug_render_only": True,
        }
        response = self.renderer.send(
            replace(request, body=json.dumps(render_payload).encode()),
            timeout=timeout,
            max_bytes=128 * 1024,
        )
        if response.status != 200:
            raise RuntimeError(
                "the private Ollama could not render the prompt"
            )
        return json.loads(response.body)["_debug_info"]["rendered_template"]

    def prompt_tokens(self, prompt):
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        bos = self.tokenizer.bos_token_id
        return ids if ids[0] == bos else [bos, *ids]

    def prefix(self, system, inputs):
        import torch

        prefix = inputs[0][:-1]
        for tokens in inputs[1:]:
            prefix = [
                left
                for left, _ in takewhile(
                    lambda pair: pair[0] == pair[1],
                    zip(prefix, tokens[:-1], strict=False),
                )
            ]
        if system not in self.prefixes:
            output = self.model(
                input_ids=torch.tensor([prefix]),
                use_cache=True,
                logits_to_keep=1,
            )
            self.prefixes[system] = (prefix, output.cache)
        saved, cache = self.prefixes[system]
        length = sum(
            1
            for _ in takewhile(
                lambda pair: pair[0] == pair[1],
                zip(saved, prefix, strict=False),
            )
        )
        work_cache = deepcopy(cache)
        work_cache.crop(length - work_cache.get_seq_length())
        work_cache.batch_repeat_interleave(len(inputs))
        return length, work_cache

    def complete_group(self, group):
        import torch
        from lmformatenforcer import JsonSchemaParser, TokenEnforcer
        from transformers import StoppingCriteria, StoppingCriteriaList

        inputs = [self.prompt_tokens(item.prompt) for item in group]
        system = group[0].payload["messages"][0]["content"]
        width = max(map(len, inputs))
        eos = self.tokenizer.eos_token_id
        grammars = [
            TokenEnforcer(
                self.tokens, JsonSchemaParser(item.payload["format"])
            )
            for item in group
        ]

        def allowed_tokens(batch_index, sequence):
            tokens = grammars[batch_index].get_allowed_tokens(
                sequence.tolist()
            )
            return tokens.allowed_tokens

        completed = [None] * len(group)

        def stop_at_decisions(sequences):
            for index, row in enumerate(sequences[:, width:]):
                if completed[index] is not None:
                    continue
                envelope = self.completion_envelope(
                    row.tolist(), len(inputs[index])
                )
                if envelope["done_reason"] == "stop" or complete_json(
                    envelope
                ):
                    envelope["done_reason"] = "stop"
                    completed[index] = envelope
                    reply = group[index].reply
                    if reply.running():
                        reply.set_result(envelope)
            return torch.tensor(
                [item is not None for item in completed],
                device=sequences.device,
            )

        class ScopeStop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return stop_at_decisions(input_ids)

        # Mask padding between the shared cached prefix and each suffix.
        # The attention mask yields the original position IDs for real tokens.
        with torch.inference_mode():
            length, cache = self.prefix(system, inputs)
            paddings = [width - len(ids) for ids in inputs]
            input_ids = [
                ids[:length] + [eos] * pad + ids[length:]
                for ids, pad in zip(inputs, paddings, strict=True)
            ]
            mask = [
                [1] * length + [0] * pad + [1] * (len(ids) - length)
                for ids, pad in zip(inputs, paddings, strict=True)
            ]
            output = self.model.generate(
                input_ids=torch.tensor(input_ids),
                attention_mask=torch.tensor(mask),
                max_new_tokens=group[0].payload["options"]["num_predict"],
                max_time=max(
                    0.01,
                    min(item.deadline for item in group) - time.monotonic(),
                ),
                do_sample=False,
                use_cache=True,
                pad_token_id=eos,
                prefix_allowed_tokens_fn=allowed_tokens,
                stopping_criteria=StoppingCriteriaList([ScopeStop()]),
                cache=cache,
            )
        return [
            envelope or self.completion_envelope(result.tolist(), len(ids))
            for envelope, result, ids in zip(
                completed, output[:, width:], inputs, strict=True
            )
        ]

    def completion_envelope(self, result, prompt_tokens):
        eos = self.tokenizer.eos_token_id
        stopped = eos in result
        if stopped:
            result = result[: result.index(eos) + 1]
        return {
            "model": REFERENCE_NAME,
            "done": True,
            "done_reason": "stop" if stopped else "length",
            "eval_count": len(result),
            "prompt_eval_count": prompt_tokens,
            "message": {
                "role": "assistant",
                "content": self.tokenizer.decode(
                    result, skip_special_tokens=True
                ),
            },
        }

    def complete(self, prompt, payload, timeout):
        item = Completion(
            prompt, payload, time.monotonic() + timeout, Future()
        )
        if self.pending is None:
            return self.complete_group([item])[0]
        self.pending.put(item)
        try:
            return item.reply.result(timeout=timeout)
        except TimeoutError:
            item.reply.cancel()
            self.timed_out = True
            raise

    def fulfill(self, group, failure):
        # A caller may have timed out while an earlier group was generating.
        group = [
            item for item in group if item.reply.set_running_or_notify_cancel()
        ]
        if not group:
            return failure
        try:
            if failure is not None:
                raise failure
            for item, value in zip(
                group, self.complete_group(group), strict=True
            ):
                if not item.reply.done():
                    item.reply.set_result(value)
        except Exception as error:
            for item in group:
                if not item.reply.done():
                    item.reply.set_exception(error)
            return error
        return None

    def classify_batch(self, classify, queries):
        self.pending = Queue()
        try:
            with ThreadPoolExecutor(max_workers=len(queries)) as pool:
                tasks = [
                    pool.submit(timed_turn, classify, query)
                    for query in queries
                ]
                failure = None
                while not all(task.done() for task in tasks):
                    failure = self.drain_batch(failure)
                if failure is not None:
                    raise failure
                return [task.result() for task in tasks]
        finally:
            self.pending = None

    def drain_batch(self, failure):
        try:
            first = self.pending.get(timeout=0.1)
        except Empty:
            return failure
        items = [first]
        until = time.monotonic() + 0.1
        while time.monotonic() < until:
            try:
                remaining = max(0.0, until - time.monotonic())
                items.append(self.pending.get(timeout=remaining))
            except Empty:
                break
        grouped = defaultdict(list)
        for item in items:
            grouped[item.payload["messages"][0]["content"]].append(item)
        for system, group in grouped.items():
            for portion in self.prefill_groups(system, group):
                failure = self.fulfill(portion, failure)
        return failure

    def prefill_groups(self, system, group):
        first = self.prompt_tokens(group[0].prompt)
        prefix = self.prefixes.get(system, (first[:-1], None))[0]
        by_cost = []
        for item in group:
            ids = self.prompt_tokens(item.prompt)
            common = sum(
                1
                for _ in takewhile(
                    lambda pair: pair[0] == pair[1],
                    zip(prefix, ids[:-1], strict=False),
                )
            )
            by_cost.append((len(ids) - common, item))
        selected = []
        for cost, item in sorted(by_cost, key=lambda pair: pair[0]):
            if selected and (len(selected) + 1) * cost > PREFILL_TOKEN_BUDGET:
                yield selected
                selected = []
            selected.append(item)
        if selected:
            yield selected

    def send(self, request, *, timeout, max_bytes):
        from search.transport.http import HTTPResponse

        if request.method == "GET":
            response = {
                "models": [{"name": REFERENCE_NAME, "digest": ADAPTER_SHA256}]
            }
        else:
            payload = json.loads(request.body)
            started = time.monotonic()
            prompt = self.render(request, payload, timeout)
            response = self.complete(
                prompt,
                payload,
                max(0.01, timeout - (time.monotonic() - started)),
            )
        body = json.dumps(response).encode()
        if len(body) > max_bytes:
            raise ValueError("HF transport response exceeds the product limit")
        return HTTPResponse(
            200, (("Content-Type", "application/json"),), body, request.url
        )


def complete_json(envelope):
    try:
        value = json.loads(envelope["message"]["content"])
    except json.JSONDecodeError:
        return False
    return (
        isinstance(value, dict)
        and value.keys() == {"decision"}
        and value["decision"] in LABELS
    )


def main():
    from search.api.conversation.engine import _scope_text
    from search.scope import OllamaScopeClassifier

    class HFReference(OllamaScopeClassifier):
        model = REFERENCE_NAME
        model_digest = ADAPTER_SHA256
        deadline_seconds = REFERENCE_DEADLINE

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    for name in ("snapshot", "adapter", "dev", "controls", "checkpoint"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    verify_host()
    rows, later = frozen_dev(args.dev, args.controls)
    model = load_adapter(args.snapshot, args.adapter)
    transport = HFTransport(args.origin, args.snapshot, model)
    scope = HFReference(transport=transport)
    scope.classify(_scope_text(WARM_QUERY), initial_turn=True)
    metrics = score_scope(
        lambda query: classify_turn(scope, transport, query),
        rows,
        checkpoint=args.checkpoint,
        batch=transport.classify_batch if args.batch_size > 1 else None,
        batch_size=args.batch_size,
        identity={
            "model_digest": ADAPTER_SHA256,
            "base_revision": BASE_REVISION,
            "product_revision": PRODUCT_REVISION,
            "dev_digest": DEV_SHA256,
            "controls_digest": CONTROLS_SHA256,
            "deadline_seconds": REFERENCE_DEADLINE,
            "later_turns_excluded": later,
        },
    )
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
