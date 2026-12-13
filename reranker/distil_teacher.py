"""Score the exact screened training bundle on the research GPU."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

from reranker.distil_data import pairs, verified_groups
from reranker.distil_model import (
    CAP,
    RECIPE,
    TEACHER_HASH,
    as_rows,
    batch_logits,
    encode,
    load_pinned,
    require_pascal,
    use_standard_ops,
)


def score_groups(model, tokenizer, groups, batch_size):
    import torch

    flat = [pair for row in groups for pair in pairs(row)]
    encoded = []
    for start in range(0, len(flat), 128):
        chunk = flat[start : start + 128]
        encoded.extend(
            as_rows(encode(tokenizer, chunk, True, RECIPE["max_tokens"]))
        )
    order = sorted(
        range(len(flat)), key=lambda i: len(encoded[i]["input_ids"])
    )
    scores = [None] * len(flat)
    with torch.inference_mode():
        for start in range(0, len(flat), batch_size):
            ids = order[start : start + batch_size]
            values = batch_logits(
                model, tokenizer, [encoded[i] for i in ids], True, "cuda"
            )
            for i, score in zip(ids, values.tolist(), strict=True):
                if not math.isfinite(score):
                    raise ValueError("nonfinite teacher score")
                scores[i] = score
            if start % (batch_size * 25) == 0:
                print(
                    f"teacher scored {start + len(ids)}/{len(flat)}",
                    file=sys.stderr,
                )
    widths = [1 + len(group["negatives"]) for group in groups]
    scores = iter(scores)
    return [[next(scores) for _ in range(width)] for width in widths]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= CAP:
        parser.error("batch size must be within the shipping candidate cap")
    start = time.monotonic()
    use_standard_ops()
    import torch
    import transformers

    groups = verified_groups(sys.stdin.buffer.read(), RECIPE["groups_sha256"])
    require_pascal()
    torch.cuda.reset_peak_memory_stats()
    tokenizer, model = load_pinned(args.teacher, "teacher")
    values = score_groups(
        model.to("cuda").eval(), tokenizer, groups, args.batch_size
    )
    json.dump(
        {
            "groups_sha256": RECIPE["groups_sha256"],
            "teacher_weights_sha256": TEACHER_HASH,
            "logits": values,
            "summary": {
                "groups": len(values),
                "passages": sum(map(len, values)),
                "batch_size": args.batch_size,
                "seconds": time.monotonic() - start,
                "peak_allocated_mib": torch.cuda.max_memory_allocated()
                / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "torch": torch.__version__,
                "transformers": transformers.__version__,
            },
        },
        sys.stdout,
        allow_nan=False,
    )
    print()


if __name__ == "__main__":
    main()
