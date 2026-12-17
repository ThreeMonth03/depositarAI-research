"""Measure scope adaptation on synthetic token IDs and save no checkpoint."""

import argparse
from functools import partial
import json
from pathlib import Path
import statistics
import time

from scopeft.adapter import build_adapter, load_text_model

SEQUENCE_LENGTH = 512
COMPLETION_LENGTH = 16


def adapter_loss(adapter, tokens):
    import torch.nn.functional as functional

    width = COMPLETION_LENGTH + 1
    logits = adapter(tokens, logits_to_keep=width).logits
    targets = tokens[:, -COMPLETION_LENGTH:]
    return functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.size(-1)),
        targets.reshape(-1),
    )


def probe_loss(model):
    import torch
    from torch import nn
    from torch.nn import functional

    model.eval()
    head = nn.Linear(model.config.hidden_size, 3, device="cuda")

    def loss(tokens):
        with torch.no_grad():
            hidden = model.model(tokens).last_hidden_state[:, -1]
        labels = torch.arange(tokens.shape[0], device="cuda") % 3
        return functional.cross_entropy(head(hidden), labels)

    return loss, head.parameters()


def optimizer_step(optimizer, loss, tokens):
    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    value = loss(tokens)
    value.backward()
    optimizer.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if not torch.isfinite(value).item():
        raise RuntimeError("the optimizer step produced a non-finite loss")
    return elapsed


def measure(args):
    import torch

    if torch.cuda.get_device_capability() != (6, 1):
        raise RuntimeError("this benchmark targets Pascal sm_61")
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    if args.method == "probe":
        model = load_text_model(args.snapshot, nf4=True)
        loss, parameters = probe_loss(model)
    else:
        model = build_adapter(args.snapshot, nf4=args.method == "qlora")
        loss = partial(adapter_loss, model)
        parameters = (p for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(parameters, lr=1e-4)
    tokens = torch.randint(
        0,
        model.config.vocab_size,
        (args.batch, SEQUENCE_LENGTH),
        device="cuda",
    )
    optimizer_step(optimizer, loss, tokens)
    samples = [
        optimizer_step(optimizer, loss, tokens) for _ in range(args.steps)
    ]
    return {
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "median_step_s": statistics.median(samples),
        "step_samples_s": samples,
        "status": "ok",
    }


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("method", choices=("qlora", "probe", "lora-fp32"))
    parser.add_argument("--batch", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--steps", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    try:
        metrics = measure(args)
    except torch.OutOfMemoryError:
        metrics = {
            "status": "oom",
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        }
    print(json.dumps({"method": args.method, "batch": args.batch, **metrics}))


if __name__ == "__main__":
    main()
