"""Apply digest-bound coordinator exclusions to scope candidates."""

from embedding.artifacts import (
    jsonl,
    private_file,
    sha256,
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
