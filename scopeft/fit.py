"""Fit a rank-16 QLoRA adapter using the frozen training split only."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

from embedding.artifacts import jsonl, private_directory, private_file, sha256
from scopeft.adapter import build_adapter

MANIFEST_SHA256 = (
    "ea093293b52357d3d4d1d50691016cec40d1af2d9ff2fc84515b6c42f4c4bb87"
)
PUBLIC_TRAIN_SHA256 = (
    "7bdc55197c7d41e15b28762e2d3f98cd281bdd97d74ffe8bf42f69a68484bf8b"
)
PUBLIC_TRAIN_COUNTS = {"search": 232, "out_of_scope": 239, "unsafe": 238}
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
LABELS = ("search", "out_of_scope", "unsafe")
SEED = 17
EPOCHS = 2
ACCUMULATION = 8
MAX_TOKENS = 512
LR = 1e-4
MINUTES = 90


def frozen_manifest(path):
    """Load only the digest-bound, adjudicated Phase 1 manifest."""
    path = private_file(path)
    if sha256(path) != MANIFEST_SHA256:
        raise ValueError("expected the final screened Phase 1 manifest")
    return json.loads(path.read_bytes())


def split_rows(path, manifest, split):
    """Bind the supplied split to its Phase 1 file, order and counts."""
    path = private_file(path)
    spec = manifest["splits"][split]
    if sha256(path) != spec["sha256"]:
        raise ValueError("input digest differs from the frozen split")
    rows = list(jsonl(path))
    if len(rows) != spec["rows"]:
        raise ValueError("input count differs from the frozen split")
    return rows


def completion_tokens(tokenizer, messages):
    prefix = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
    )
    full = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=False,
    )
    target = full[len(prefix) :]
    if (
        not prefix
        or not target
        or full[: len(prefix)] != prefix
        or len(full) > MAX_TOKENS
    ):
        raise ValueError("invalid or overlong completion boundary")
    if (
        target[-1] != tokenizer.eos_token_id
        or tokenizer.decode(target, skip_special_tokens=True)
        != messages[-1]["content"]
    ):
        raise ValueError("target must contain the exact completion and EOS")
    return full, len(target)


def load_training(args):
    from transformers import AutoTokenizer

    manifest = frozen_manifest(args.manifest)
    if (args.snapshot / "revision").read_text().strip() != BASE_REVISION:
        raise ValueError("expected the Phase 0 base checkpoint revision")
    for name, digest in manifest["tokenizer_sha256"].items():
        if sha256(args.tokenizer / name) != digest:
            raise ValueError("tokenizer digest differs from Phase 1")
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True, fix_mistral_regex=True
    )
    train = private_file(args.train)
    if sha256(train) != PUBLIC_TRAIN_SHA256:
        raise ValueError("expected the screened public-source training subset")
    examples = []
    counts = Counter()
    for row in jsonl(train):
        messages = row["messages"]
        label = json.loads(messages[-1]["content"])["decision"]
        if label not in LABELS:
            raise ValueError("unexpected training label")
        counts[label] += 1
        examples.append(completion_tokens(tokenizer, messages))
    if counts != PUBLIC_TRAIN_COUNTS:
        raise ValueError("label counts differ from the frozen training split")
    return examples


def optimizer_update(model, optimizer, batch, parameters):
    import torch
    from torch.nn.functional import cross_entropy

    optimizer.zero_grad(set_to_none=True)
    losses = []
    for tokens, completion_length in batch:
        inputs = torch.tensor([tokens], device="cuda")
        logits = model(inputs, logits_to_keep=completion_length + 1).logits
        loss = cross_entropy(logits[0, :-1], inputs[0, -completion_length:])
        (loss / len(batch)).backward()
        losses.append(loss.detach())
    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    value = torch.stack(losses).mean().item()
    if not math.isfinite(value):
        raise RuntimeError("non-finite completion loss")
    return value


def train_epochs(model, examples, output, started):
    import torch
    from transformers import get_linear_schedule_with_warmup

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LR)
    steps = EPOCHS * math.ceil(len(examples) / ACCUMULATION)
    schedule = get_linear_schedule_with_warmup(
        optimizer, math.ceil(steps * 0.05), steps
    )
    shuffled = list(examples)
    rng = random.Random(SEED)
    for epoch in range(1, EPOCHS + 1):
        rng.shuffle(shuffled)
        losses = []
        for i in range(0, len(shuffled), ACCUMULATION):
            if time.monotonic() - started >= MINUTES * 60:
                print(json.dumps({"budget_reached": True}), flush=True)
                return epoch - 1
            batch = shuffled[i : i + ACCUMULATION]
            losses.append(
                optimizer_update(model, optimizer, batch, parameters)
            )
            schedule.step()
            if len(losses) % 10 == 0:
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "updates_in_epoch": len(losses),
                            "elapsed_s": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
        model.save_pretrained(output / f"epoch-{epoch}")
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "completed": True,
                    "updates_in_epoch": len(losses),
                    "mean_completion_loss": sum(losses) / len(losses),
                    "elapsed_s": time.monotonic() - started,
                }
            ),
            flush=True,
        )
    return EPOCHS


def fit(args):
    import torch

    if torch.cuda.get_device_capability() != (6, 1):
        raise RuntimeError("this run is pinned to Pascal sm_61")
    started = time.monotonic()
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    examples = load_training(args)
    print(
        json.dumps(
            {
                "training_rows": len(examples),
                "tokens_per_epoch": sum(len(tokens) for tokens, _ in examples),
                "target_tokens_per_epoch": sum(count for _, count in examples),
            }
        ),
        flush=True,
    )
    model = build_adapter(args.snapshot, alpha=16, dropout=0.05)
    completed = train_epochs(model, examples, args.output, started)
    if not completed:
        raise RuntimeError("training stopped before completing one epoch")
    return {
        "epochs": completed,
        "seed": SEED,
        "elapsed_s": time.monotonic() - started,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("snapshot", "tokenizer", "manifest", "train", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    args.output = private_directory(args.output)
    print(json.dumps(fit(args)), flush=True)


if __name__ == "__main__":
    main()
