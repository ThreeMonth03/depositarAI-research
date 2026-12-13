"""Train one FP32 mmBERT cross-encoder on screened query groups."""

import argparse
import hashlib
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

from reranker.distil_bench import compare_latency
from reranker.distil_data import pairs
from reranker.distil_model import (
    CAP,
    RECIPE,
    as_rows,
    batch_logits,
    encode,
    load_pinned,
    require_pascal,
    use_standard_ops,
)


def prepare_examples(tokenizer, stream, expected_digest):
    content = stream.read()
    if hashlib.sha256(content).hexdigest() != expected_digest:
        raise ValueError("training input digest mismatch")
    examples = []
    for line in content.splitlines():
        row = json.loads(line)
        group, scores = row["group"], row["teacher"]
        inputs = pairs(group)
        if not 2 <= len(inputs) == len(scores) <= CAP or not all(
            map(math.isfinite, scores)
        ):
            raise ValueError("invalid distillation group")
        encoding = encode(tokenizer, inputs, False, RECIPE["train_tokens"])
        examples.append((as_rows(encoding), scores))
    if not examples:
        raise ValueError("empty training examples")
    return examples


def adapters(model):
    """Train low-rank additions on the combined QKV and output projections."""
    from torch import nn

    class Adapter(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.up = nn.Linear(8, base.out_features, bias=False)
            self.down = nn.Linear(base.in_features, 8, bias=False)
            nn.init.zeros_(self.up.weight)

        def forward(self, features):
            return self.base(features) + self.up(self.down(features)) * 2

    model.requires_grad_(False)
    model.head.requires_grad_(True)
    model.classifier.requires_grad_(True)
    for layer in model.model.layers:
        for name in ("Wqkv", "Wo"):
            setattr(layer.attn, name, Adapter(getattr(layer.attn, name)))


def merge_adapters(model):
    import torch

    with torch.no_grad():
        for layer in model.model.layers:
            for name in ("Wqkv", "Wo"):
                adapter = getattr(layer.attn, name)
                adapter.base.weight.addmm_(
                    adapter.up.weight, adapter.down.weight, alpha=2
                )
                setattr(layer.attn, name, adapter.base)


def loss_for_group(logits, teacher):
    import torch
    from torch.nn import functional as functional

    temperature = RECIPE["temperature"]
    teacher_targets = torch.softmax(
        logits.new_tensor(teacher) / temperature, 0
    )
    soft = (
        functional.kl_div(
            functional.log_softmax(logits / temperature, 0),
            teacher_targets,
            reduction="sum",
        )
        * temperature**2
    )
    hard = -functional.log_softmax(logits, 0)[0]
    return (1 - RECIPE["hard_label_weight"]) * soft + RECIPE[
        "hard_label_weight"
    ] * hard


def update_groups(model, tokenizer, batch, optimizer, params):
    import torch

    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device="cuda")
    for encoding, scores in batch:
        student = batch_logits(model, tokenizer, encoding, False, "cuda")
        loss = loss_for_group(student, scores)
        (loss / len(batch)).backward()
        total += loss.detach()
    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()
    return total.item() / len(batch)


def fit(model, tokenizer, examples, learning_rate):
    import torch

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.01)
    chunk = RECIPE["accumulate_groups"]
    steps = RECIPE["epochs"] * math.ceil(len(examples) / chunk)
    warmup = max(1, round(RECIPE["warmup_fraction"] * steps))
    rng = random.Random(RECIPE["seed"])
    step, losses = 0, []
    for epoch in range(RECIPE["epochs"]):
        rng.shuffle(examples)
        batches = itertools.batched(examples, chunk)
        for batch in batches:
            step += 1
            factor = min(
                step / warmup, (steps + 1 - step) / (steps + 1 - warmup)
            )
            optimizer.param_groups[0]["lr"] = learning_rate * factor
            losses.append(
                update_groups(model, tokenizer, batch, optimizer, params)
            )
            if step == 1 or step % 25 == 0 or step == steps:
                print(
                    f"train epoch={epoch + 1} step={step}/{steps} "
                    f"loss={losses[-1]:.5f}",
                    file=sys.stderr,
                    flush=True,
                )
    return {
        "steps": step,
        "epochs": RECIPE["epochs"],
        "trainable_parameters": sum(p.numel() for p in params),
        "first_step_loss": losses[0],
        "last_step_loss": losses[-1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("small", "base"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--training-sha256", required=True)
    parser.add_argument("--benchmark-teacher", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    use_standard_ops()
    import torch
    import transformers
    from safetensors.torch import save

    torch.manual_seed(RECIPE["seed"])
    require_pascal()
    torch.cuda.reset_peak_memory_stats()
    tokenizer, model = load_pinned(args.model, args.arm)
    examples = prepare_examples(
        tokenizer, sys.stdin.buffer, args.training_sha256
    )
    lora = args.arm == "base"
    learning_rate = RECIPE["learning_rate"]
    if lora:
        adapters(model)
        learning_rate = RECIPE["adapter_learning_rate"]
    model = model.to("cuda").train()
    metrics = fit(model, tokenizer, examples, learning_rate)
    if lora:
        merge_adapters(model)
    metrics.update(
        {
            "arm": args.arm,
            "groups": len(examples),
            "seconds": time.monotonic() - start,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "training_sha256": args.training_sha256,
        }
    )
    tensors = {
        name: value.detach().cpu().contiguous()
        for name, value in model.state_dict().items()
    }
    sys.stdout.buffer.write(save(tensors, metadata={"format": "pt"}))
    sys.stdout.buffer.flush()
    print(
        "RR13_METRICS " + json.dumps(metrics, sort_keys=True), file=sys.stderr
    )
    if args.benchmark_teacher:
        model.zero_grad(set_to_none=True)
        serving = compare_latency(model, tokenizer, args.benchmark_teacher)
        print(
            "RR13_LATENCY " + json.dumps(serving, sort_keys=True),
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
