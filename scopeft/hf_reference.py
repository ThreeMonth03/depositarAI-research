"""Replay the selected HF adapter under the product scope JSON contract."""

import argparse
from itertools import takewhile
import json
import os
from pathlib import Path
import time

from scope12.evaluate import WARM_QUERY
from scope12.model_io import ScopeTransport
from scopeft.fit import BASE_REVISION
from scopeft.merge_served import ADAPTER_SHA256, check_adapter
from scopeft.replay import (
    CONTROLS_SHA256,
    DEV_SHA256,
    PRODUCT_REVISION,
    ReplayTransport,
    classify_turn,
    frozen_dev,
    score_scope,
    verify_host,
)
from scopeft.stage_served import BASE_MODEL

REFERENCE_NAME = "ministral-3:hf-r16-reference"
REFERENCE_DEADLINE = 600


def load_adapter(snapshot, adapter):
    import bitsandbytes as bnb
    from peft import PeftModel
    import torch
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

    def complete(self, prompt, payload, timeout):
        from lmformatenforcer import JsonSchemaParser, TokenEnforcer
        import torch

        options = payload["options"]
        inputs = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        )
        if inputs.input_ids[0, 0] != self.tokenizer.bos_token_id:
            inputs = self.tokenizer(
                self.tokenizer.bos_token + prompt,
                return_tensors="pt",
                add_special_tokens=False,
            )
        tokens = inputs.input_ids.shape[-1]
        token_ids = inputs.input_ids[0].tolist()
        system = payload["messages"][0]["content"]
        previous, cache = self.prefixes.get(system, ([], None))
        if cache is not None:
            common = sum(
                1
                for _ in takewhile(
                    lambda pair: pair[0] == pair[1], zip(previous, token_ids)
                )
            )
            cache_length = cache.get_seq_length()
            prefix_length = min(common, tokens - 1, cache_length)
            cache.crop(prefix_length - cache_length)
        grammar = TokenEnforcer(
            self.tokens, JsonSchemaParser(payload["format"])
        )

        def allowed_tokens(_batch, sequence):
            return grammar.get_allowed_tokens(sequence.tolist()).allowed_tokens

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=options["num_predict"],
                max_time=timeout,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
                prefix_allowed_tokens_fn=allowed_tokens,
                cache=cache,
                return_dict_in_generate=True,
            )
        self.prefixes[system] = (token_ids, output.cache)
        result = output.sequences[0, tokens:].tolist()
        stopped = result[-1] == self.tokenizer.eos_token_id
        return {
            "model": REFERENCE_NAME,
            "done": True,
            "done_reason": "stop" if stopped else "length",
            "eval_count": len(result),
            "prompt_eval_count": tokens,
            "message": {
                "role": "assistant",
                "content": self.tokenizer.decode(
                    result, skip_special_tokens=True
                ),
            },
        }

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
    for name in ("snapshot", "adapter", "dev", "controls", "checkpoint"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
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
