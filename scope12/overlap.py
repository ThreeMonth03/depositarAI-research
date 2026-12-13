"""Apply the B-v4 lexical, semantic and catalog-record overlap checks."""

import argparse
from collections import Counter
import json
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    settings,
    sha256,
    write_jsonl,
)
from embedding.catalog import normalized
from embedding.dedup import cpu_encoder, overlaps
from reranker.mining import product_cpu, product_window
from reranker.screen import overlap_model, references

CHECKS = ("normalized_exact", "near_duplicate", "catalog_record")


def load_rows(path):
    rows = list(jsonl(private_file(path)))
    if not rows or len(rows) != len({row["id"] for row in rows}):
        raise ValueError("expected non-empty rows with distinct ids")
    return rows


def group(row):
    return row["source"], row["family"]


def texts(row):
    return row["query"], *row["fields"]


def match(rows, questions, records, encode):
    conf = settings()
    hits = overlaps(
        (text for row in rows for text in texts(row)),
        questions,
        encode,
        conf["lexical_threshold"],
        conf["semantic_threshold"],
        check=product_window,
    )
    reference_keys = {normalized(text) for text in questions}
    exact = {text for text in hits if normalized(text) in reference_keys}
    near = hits - exact
    flags = dict.fromkeys(CHECKS, None)
    flags["normalized_exact"] = {
        group(row) for row in rows if exact.intersection(texts(row))
    }
    flags["near_duplicate"] = {
        group(row) for row in rows if near.intersection(texts(row))
    }
    flags["catalog_record"] = {
        group(row) for row in rows if f"catalog/{row['record']}" in records
    }
    return flags


def checked_split(rows, questions, records, encode):
    flags = match(rows, questions, records, encode)
    drops = set().union(*flags.values())
    kept = [row for row in rows if group(row) not in drops]
    if not kept or any(match(kept, questions, records, encode).values()):
        raise ValueError("overlap recheck failed")
    return kept, {key: len(families) for key, families in flags.items()}


def screen_dev(groups, questions, model, output):
    rows = load_rows(groups)
    encode = cpu_encoder(model, 4)
    kept, counts = checked_split(rows, *references(questions, "dev"), encode)
    write_jsonl(output, kept)
    receipt = {
        "stage": "dev",
        "input_sha256": sha256(groups),
        "output_sha256": sha256(output),
        "dev_sha256": sha256(questions),
        "model": overlap_model(model),
        "removed": len(rows) - len(kept),
        "kept": len(kept),
        "kept_labels": Counter(row["construction"] for row in kept),
        **counts,
    }
    write_jsonl(output.with_name("dev-receipt.json"), [receipt])
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("groups", "questions", "cpu-model", "work"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    product_cpu(4)
    output = private_directory(args.work) / "after-dev.jsonl"
    receipt = screen_dev(args.groups, args.questions, args.cpu_model, output)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
