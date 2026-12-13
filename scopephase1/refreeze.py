"""Apply the digest-bound coordinator receipt and freeze the screened rows."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from embedding.artifacts import (
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from scope12.overlap import load_rows
from scope12.prepare import screened_candidates
from scopephase1.screen import VALIDATION_FAMILIES, split_counts


def partition_summary(rows, minimum):
    labels, families = split_counts(rows)
    validation = Counter(
        row["question_family"]
        for row in rows
        if row["partition"] == "validation"
    )
    if set(validation) != VALIDATION_FAMILIES:
        raise ValueError("the frozen validation families must all remain")
    if min(validation.values()) < minimum:
        raise ValueError("a validation family is below the required row count")
    return {
        "rows": len(rows),
        "rows_by_partition": {
            key: sum(value.values()) for key, value in labels.items()
        },
        "labels_by_partition": labels,
        "families_by_partition": families,
        "smallest_validation_family": min(validation.values()),
    }


def freeze(groups, drops, work, expected_sha256, minimum):
    input_digest = sha256(private_file(groups))
    drop_digest = sha256(private_file(drops))
    if input_digest != expected_sha256:
        raise ValueError("the input differs from the frozen manifest")
    before = partition_summary(load_rows(groups), minimum)
    rows, counts = screened_candidates(groups, drops)
    after = partition_summary(rows, minimum)
    if before["families_by_partition"] != after["families_by_partition"]:
        raise ValueError("the coordinator screen removed an entire family")
    heldout = counts["heldout_dropped"]
    probes = counts["probe_dropped"]
    union = counts["union_dropped"]
    if not max(heldout, probes) <= union <= heldout + probes:
        raise ValueError(
            "inconsistent overlap totals in the coordinator receipt"
        )
    if sha256(groups) != input_digest or sha256(drops) != drop_digest:
        raise ValueError("an input changed during screening")

    output = work / "screened.jsonl"
    manifest = work / "screened-manifest.json"
    if output.exists() or manifest.exists():
        raise FileExistsError("use a fresh directory for each screened freeze")
    write_jsonl(output, rows)
    receipt = {
        "source_sha256": input_digest,
        "coordinator_receipt_sha256": drop_digest,
        "screened_sha256": sha256(output),
        "minimum_validation_family_rows": minimum,
        "screen": counts,
        **after,
    }
    write_jsonl(manifest, [receipt])
    return {"screen": counts, **after}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("groups", "drops", "work"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument(
        "--minimum-validation-family-rows", type=int, required=True
    )
    args = parser.parse_args()
    if args.minimum_validation_family_rows < 1:
        parser.error("the validation-family minimum must be positive")
    os.umask(0o077)
    report = freeze(
        args.groups,
        args.drops,
        private_directory(args.work),
        args.expected_sha256,
        args.minimum_validation_family_rows,
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
