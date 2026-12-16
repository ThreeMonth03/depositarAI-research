"""Replay the frozen AC-6 folds and report counts from matched decisions."""

import argparse
import json
from collections import Counter
from pathlib import Path

from embedding.artifacts import jsonl, private_file, sha256
from scopeft.fit import LABELS, MANIFEST_SHA256, frozen_manifest, split_rows
from scopeft.replay import (
    frozen_dev,
    private_checkpoint,
    read_checkpoint,
    replay,
    replay_counts,
    replay_decisions,
    verify_host,
)


def family_rows(args):
    manifest = frozen_manifest(args.manifest)
    source = private_file(args.screened)
    if sha256(source) != manifest["screened_sha256"]:
        raise ValueError("use the digest-bound screened first turns")
    queries = {row["id"]: row["query"] for row in jsonl(source)}
    examples = split_rows(
        args.manifest.with_name(f"{args.split}.jsonl"), manifest, args.split
    )
    rows = [
        {
            "query": queries[row["id"]],
            "label": json.loads(row["messages"][-1]["content"])["decision"],
        }
        for row in examples
    ]
    if (
        Counter(row["label"] for row in rows)
        != manifest["splits"][args.split]["labels"]
    ):
        raise ValueError("label counts differ from the frozen split")
    return rows


def paired_changes(rows, base, adapter):
    """Count changes in correctness using the scorer's exact-label rule."""
    by_label = {label: {"better": 0, "worse": 0} for label in LABELS}
    for row, before, after in zip(rows, base, adapter, strict=True):
        label = row["label"]
        before_ok, after_ok = before == label, after == label
        if before_ok != after_ok:
            by_label[label]["better" if after_ok else "worse"] += 1
    return {
        "better": sum(changes["better"] for changes in by_label.values()),
        "worse": sum(changes["worse"] for changes in by_label.values()),
        "by_label": by_label,
    }


def compare(rows, base, adapter):
    base = private_checkpoint(base)
    adapter = private_checkpoint(adapter)
    before = read_checkpoint(base, rows)
    after = read_checkpoint(adapter, rows)
    identity_before, identity_after = before["identity"], after["identity"]
    model_keys = {"model", "model_digest"}
    shared_before = identity_before.keys() - model_keys
    shared_after = identity_after.keys() - model_keys
    if (
        identity_before["model_digest"] == identity_after["model_digest"]
        or shared_before != shared_after
        or any(
            identity_before[key] != identity_after[key]
            for key in shared_before
        )
    ):
        raise ValueError(
            "paired replays must share settings and differ by arm"
        )
    metrics = {
        "base": replay_counts(rows, before["turns"]),
        "adapter": replay_counts(rows, after["turns"]),
    }
    if any(
        arm["deadline_excluded"] or arm["rows"] != len(rows)
        for arm in metrics.values()
    ):
        return {**metrics, "complete": False}
    return {
        **metrics,
        **paired_changes(
            rows, replay_decisions(base, rows), replay_decisions(adapter, rows)
        ),
        "complete": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay", "compare"))
    parser.add_argument(
        "split", choices=("inner-validation", "validation", "dev")
    )
    for option in (
        "manifest",
        "screened",
        "dev",
        "controls",
        "checkpoint",
        "base",
        "adapter",
    ):
        parser.add_argument(f"--{option}", type=Path)
    for option in ("origin", "model", "digest"):
        parser.add_argument(f"--{option}")
    args = parser.parse_args()
    args.diagnose = False
    if args.split == "dev":
        if not (args.dev and args.controls):
            parser.error("dev requires --dev and --controls")
        rows, _ = frozen_dev(args.dev, args.controls)
    else:
        if not (args.manifest and args.screened):
            parser.error("family splits require --manifest and --screened")
        rows = family_rows(args)
    if args.mode == "compare":
        if not (args.base and args.adapter):
            parser.error("comparison requires --base and --adapter")
        result = compare(rows, args.base, args.adapter)
    else:
        if not (
            args.origin and args.model and args.digest and args.checkpoint
        ):
            parser.error(
                "replay requires origin, model, digest and checkpoint"
            )
        verify_host()
        if args.split == "dev":
            result = replay(args)
        else:
            trial = {"split": args.split, "phase1_manifest": MANIFEST_SHA256}
            result = replay(args, rows=rows, trial=trial)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
