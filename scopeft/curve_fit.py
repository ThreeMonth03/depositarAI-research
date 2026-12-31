"""Train the request filter again, with a part of its messages.

The nine trainings of Issue #55 differ only in this part and in the seed. All
other settings and functions come from the published training, so this program
needs its tag in a second folder:

    git worktree add ../first-round archive/first-round
    PYTHONPATH=../first-round python -m scopeft.curve_fit \\
        MODEL TOKENIZER MANIFEST TRAIN OUTPUT half 17
"""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

SHARES = {"quarter": 1 / 4, "half": 1 / 2, "all": 1}
SEEDS = (17, 29, 43)
# The rules of #55: messages to search, off-topic and unsafe
LABELS = ("search", "out_of_scope", "unsafe")
COUNTS = {
    "quarter": {(58, 60, 59)},
    "half": {(116, 119, 119), (117, 118, 119)},
    "all": {(232, 239, 238)},
}


def part(kinds, share, seed):
    """Choose rows so that each kind keeps its share.

    For one seed, the smaller parts are inside the larger ones.
    """
    rng = random.Random(seed)
    order = []
    for kind in sorted(set(kinds)):
        rows = [row for row, other in enumerate(kinds) if other == kind]
        rng.shuffle(rows)
        order += [
            ((place + 0.5) / len(rows), rng.random(), row)
            for place, row in enumerate(rows)
        ]
    chosen = sorted(order)[: round(share * len(kinds))]
    return sorted(row for _, _, row in chosen)


def batches(examples, count, size, seed):
    """Read COUNT examples in groups of SIZE, one shuffled pass after another.

    With all examples, this is the first pass of the published training.
    """
    rng = random.Random(seed)
    shuffled = list(examples)
    order = []
    while len(order) < count:
        rng.shuffle(shuffled)
        order += shuffled
    order = order[:count]
    return [order[start : start + size] for start in range(0, count, size)]


def kinds_of(train):
    with train.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    return [
        (row["question_family"], row["messages"][-1]["content"])
        for row in rows
    ]


def draws(kinds):
    """Choose the rows of all nine trainings, and compare with the rules.

    Every kind keeps its share, but the sums could still miss the numbers that
    we published. Then no training should start.
    """
    labels = [json.loads(content)["decision"] for _, content in kinds]
    chosen = {}
    for seed in SEEDS:
        for name, share in SHARES.items():
            rows = part(kinds, share, seed)
            found = [labels[row] for row in rows]
            counts = tuple(found.count(label) for label in LABELS)
            if counts not in COUNTS[name]:
                raise ValueError(f"{name} {seed} has other counts: {counts}")
            chosen[name, seed] = rows
    return chosen


def say(**values):
    print(json.dumps(values), flush=True)


def train(model, groups, seconds):
    """Take one step for each group, with the published learning rates."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    # The type checker doesn't see the folder of the tag.
    from scopeft import fit  # pyright: ignore[reportAttributeAccessIssue]

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=fit.LR)
    # The published training planned two passes and saved the first one.
    steps = fit.EPOCHS * len(groups)
    schedule = get_linear_schedule_with_warmup(
        optimizer, math.ceil(steps * 0.05), steps
    )
    losses = []
    for step, group in enumerate(groups, 1):
        rate = optimizer.param_groups[0]["lr"]
        losses.append(
            fit.optimizer_update(model, optimizer, group, parameters)
        )
        schedule.step()
        say(step=step, lr=rate, loss=losses[-1], s=seconds())
    return sum(losses) / len(losses)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    for name in ("snapshot", "tokenizer", "manifest", "train", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("part", choices=SHARES)
    parser.add_argument("seed", choices=SEEDS, type=int)
    args = parser.parse_args()

    import torch

    from scopeft import fit  # pyright: ignore[reportAttributeAccessIssue]
    from scopeft.adapter import (  # pyright: ignore[reportMissingImports]
        build_adapter,
    )

    started = time.monotonic()
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    # It also checks the hashes of all files, as in the published training.
    examples = fit.load_training(args)
    rows = draws(kinds_of(args.train))[args.part, args.seed]
    order = batches(rows, len(examples), fit.ACCUMULATION, args.seed)
    say(
        part=args.part,
        seed=args.seed,
        messages=len(rows),
        steps=len(order),
        # The weights can't show later which messages came in which step.
        order_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest(),
    )
    groups = [[examples[row] for row in group] for group in order]
    model = build_adapter(args.snapshot, alpha=16, dropout=0.05)
    loss = train(model, groups, lambda: time.monotonic() - started)
    model.save_pretrained(args.output)
    say(
        done=True,
        mean_completion_loss=loss,
        elapsed_s=time.monotonic() - started,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    main()
