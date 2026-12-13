"""Score fixed development or coordinator-owned held-out pools on CPU."""

import hashlib
import json
import math
import os
import socket
import sys
from pathlib import Path

from embedding.artifacts import jsonl, private_file, sha256
from reranker.distil_metrics import compare
from reranker.distil_model import (
    CAP,
    PROMPT,
    RECIPE,
    as_rows,
    batch_logits,
    encode,
    load_checkpoint,
    load_pinned,
    use_standard_ops,
)
from reranker.mining import product_window


def validate_calls(row, size):
    indices = [index for call in row["calls"] for index in call]
    cached = row.get("cache_hits", [])
    if any(not 1 <= len(call) <= CAP for call in row["calls"]):
        raise ValueError("invalid candidate calls")
    if any(type(i) is not int for i in (*indices, *cached)):
        raise ValueError("invalid replay index")
    if sorted([*indices, *cached]) != list(range(size)):
        raise ValueError("calls and cache do not partition the pool")


def validate_pool(row):
    entries = row["entries"]
    if not 1 <= len(entries) <= CAP * 2:
        raise ValueError("invalid pool size")
    if len({item["id"] for item in entries}) != len(entries):
        raise ValueError("duplicate passage")
    if len({item["input_order"] for item in entries}) != len(entries):
        raise ValueError("duplicate input rank")
    if any(g not in (None, 0, 1, 2) for g in row["marks"].values()):
        raise ValueError("invalid grade")
    for item in entries:
        if not all(
            isinstance(item[k], str) and item[k].strip()
            for k in ("id", "query", "passage")
        ):
            raise ValueError("invalid pool passage")
    if "calls" in row:
        validate_calls(row, len(entries))


def load_pools(path, expected):
    if sha256(private_file(path)) != expected:
        raise ValueError("pool digest mismatch")
    rows = list(jsonl(path))
    if not rows or len({row["key"] for row in rows}) != len(rows):
        raise ValueError("invalid pool keys")
    for row in rows:
        validate_pool(row)
    return rows


def pool_pairs(row):
    return [(item["query"], item["passage"]) for item in row["entries"]]


def model_scores(rows, model, tokenizer, teacher):
    import torch

    # Pairs score independently. Use the #10 length bucketing and reuse
    # repeated pairs to avoid unnecessary forwarding and padding.
    pairs = list(
        dict.fromkeys(pair for row in rows for pair in pool_pairs(row))
    )
    encoded = []
    for start in range(0, len(pairs), 128):
        product_window()
        chunk = pairs[start : start + 128]
        encoded.extend(
            as_rows(encode(tokenizer, chunk, teacher, RECIPE["max_tokens"]))
        )
    order = sorted(
        range(len(pairs)), key=lambda i: len(encoded[i]["input_ids"])
    )
    scores = {}
    batch = 8 if teacher else 16
    with torch.inference_mode():
        for start in range(0, len(pairs), batch):
            product_window()
            indices = order[start : start + batch]
            chunk = [encoded[i] for i in indices]
            values = batch_logits(
                model, tokenizer, chunk, teacher, "cpu"
            ).tolist()
            if not all(map(math.isfinite, values)):
                raise ValueError("invalid pool model score")
            scores.update(
                (pairs[index], score)
                for index, score in zip(indices, values, strict=True)
            )
            if start % (batch * 32) == 0:
                print(
                    f"Scored {len(scores)}/{len(pairs)} pairs.",
                    file=sys.stderr,
                )
    return [[scores[pair] for pair in pool_pairs(row)] for row in rows]


def dev_teacher(rows, path):
    if sha256(private_file(path)) != RECIPE["dev_teacher_scores_sha256"]:
        raise ValueError("dev teacher scores digest mismatch")
    cached = json.loads(path.read_text(encoding="utf-8"))
    digest = RECIPE["dev_pools_sha256"]
    if cached["metadata"]["inputs_sha256"]["dev-main.jsonl"] != digest:
        raise ValueError("cached scores belong to another pool")
    scores = [
        [
            cached["logits"][
                hashlib.sha256(PROMPT.format(**entry).encode()).hexdigest()
            ]
            for entry in row["entries"]
        ]
        for row in rows
    ]
    if not all(math.isfinite(value) for values in scores for value in values):
        raise ValueError("invalid cached teacher score")
    parity = compare(rows, scores, scores)
    if (
        parity["pools"] != 98
        or parity["ndcg_pools"] != 97
        or parity["anchors_in_pool"] != 97
        or parity["teacher_anchor_top1"] != 85
        or not math.isclose(
            parity["teacher_ndcg_at_10"], 0.924448, abs_tol=5e-7
        )
    ):
        raise ValueError("dev replay does not reproduce the #10 teacher")
    return scores


def cpu_only(threads=4):
    if {name for _, name in socket.if_nameindex()} - {"lo"}:
        raise RuntimeError("run in the offline network namespace")
    product_window()
    os.nice(19)
    cores = sorted(os.sched_getaffinity(0))[:threads]
    os.sched_setaffinity(0, cores)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS=str(len(cores)),
        MKL_NUM_THREADS=str(len(cores)),
    )
    use_standard_ops(len(cores))


def evaluate(args):
    cpu_only(args.threads)
    rows = load_pools(args.pools, args.pools_sha256)
    if args.dev_teacher is None:
        tokenizer, model = load_pinned(args.teacher, "teacher")
        baseline = model_scores(rows, model.eval(), tokenizer, True)
        del tokenizer, model
    else:
        if args.pools_sha256 != RECIPE["dev_pools_sha256"]:
            raise ValueError("unexpected development pool")
        baseline = dev_teacher(rows, args.dev_teacher)
    tokenizer, model = load_checkpoint(
        private_file(args.checkpoint),
        args.student_metadata,
        args.arm,
        args.checkpoint_sha256,
    )
    scores = model_scores(rows, model, tokenizer, False)
    return compare(rows, baseline, scores)


def arguments(parser):
    for flag in ("pools", "student-metadata", "checkpoint"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("pools-sha256", "checkpoint-sha256"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("--arm", choices=("small", "base"), required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
