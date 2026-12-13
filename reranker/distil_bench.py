"""Measure warmed FP32 scoring for 20-candidate synthetic catalog pools."""

import argparse
import itertools
import json
import math
import statistics
import sys
import time
from pathlib import Path

from reranker.distil_model import (
    CAP,
    load_checkpoint,
    load_pinned,
    require_pascal,
    score_call,
    use_standard_ops,
)

BATCH = 4  # Shipping Ranker.INFERENCE_BATCH_SIZE.
SCENARIOS = (
    (
        "library opening hours",
        "Library opening hours, branch, schedule and access",
    ),
    ("河川水位近十年逐日觀測", "水位測站記錄、觀測日期、水位高度及品質註記"),
    (
        "臺灣 station accessibility",
        "各車站進出動線、platform access and lifts",
    ),
)


def synthetic_pools():
    for (query, text), size in itertools.product(SCENARIOS, (3, 11, 23)):
        yield [
            (
                query,
                f"Title: {text} {index + 1}\n"
                "Formats: CSV\nTags: monitoring, schedule\n"
                f"Organization: Municipal Records Office\nDescription: "
                + (text + f". Period {index + 1}. ")
                * size,
            )
            for index in range(CAP)
        ]


def run_pool(model, tokenizer, pool, teacher):
    return [
        score
        for start in range(0, len(pool), BATCH)
        for score in score_call(
            model, tokenizer, pool[start : start + BATCH], teacher, "cuda"
        )
    ]


def measure(model, tokenizer, teacher):
    import torch

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = model.to("cuda").eval()
    pools = list(synthetic_pools())
    times = []
    for repeat in range(4):
        for pool in pools:
            start = time.perf_counter_ns()
            run_pool(model, tokenizer, pool, teacher)
            torch.cuda.synchronize()
            if repeat:
                times.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "pool_count": len(times),
        "p50_ms": statistics.median(times),
        "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }


def compare_latency(student, tokenizer, teacher_path):
    student_metrics = measure(student, tokenizer, False)
    student.to("cpu")
    tokenizer, teacher = load_pinned(teacher_path, "teacher")
    teacher_metrics = measure(teacher, tokenizer, True)
    return {
        "candidates": CAP,
        "batch_size": BATCH,
        "teacher": teacher_metrics,
        "student": student_metrics,
        "p50_ratio": student_metrics["p50_ms"] / teacher_metrics["p50_ms"],
        "p95_ratio": student_metrics["p95_ms"] / teacher_metrics["p95_ms"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("small", "base"), required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student-metadata", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    args = parser.parse_args()
    use_standard_ops()
    require_pascal()
    tokenizer, student = load_checkpoint(
        sys.stdin.buffer.read(),
        args.student_metadata,
        args.arm,
        args.checkpoint_sha256,
    )
    print(
        json.dumps(
            compare_latency(student, tokenizer, args.teacher), sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
