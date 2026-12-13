"""Apply the coordinator's digest-bound drop list before model labelling."""

import argparse
import json
import os
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from scope12.overlap import load_rows


def checked_drops(groups, path, rows):
    (receipt,) = jsonl(private_file(path))
    drops = receipt["drop_ids"]
    counts = receipt["counts"]
    if (
        receipt["input_sha256"] != sha256(groups)
        or len(drops) != len(set(drops))
        or not set(drops).issubset({row["id"] for row in rows})
        or counts["input_rows"] != len(rows)
        or counts["union_dropped"] != len(drops)
    ):
        raise ValueError("the coordinator receipt does not match the groups")
    return set(drops), counts


def screened_candidates(groups, drop_path):
    rows = load_rows(groups)
    digest = sha256(groups)
    (dev,) = jsonl(private_file(groups.with_name("dev-receipt.json")))
    if (
        dev["stage"] != "dev"
        or dev["output_sha256"] != digest
        or dev["kept"] != len(rows)
    ):
        raise ValueError("the dev receipt does not match the groups")
    drops, counts = checked_drops(groups, drop_path, rows)
    kept = [row for row in rows if row["id"] not in drops]
    if not kept:
        raise ValueError("the coordinator screen kept no candidates")
    return kept, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("groups", "drops", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    directory = private_directory(args.output.parent)
    output = directory / args.output.name
    if output.resolve() in {args.groups.resolve(), args.drops.resolve()}:
        raise ValueError("use a separate destination for screened candidates")
    rows, counts = screened_candidates(args.groups, args.drops)
    write_jsonl(output, rows)
    print(
        json.dumps(
            {
                **counts,
                "kept": len(rows),
                "groups_sha256": sha256(args.groups),
                "screened_sha256": sha256(output),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
