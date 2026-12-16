"""Screen scope candidates for family-level overlap."""

from embedding.artifacts import (
    jsonl,
    private_file,
    settings,
)
from embedding.catalog import normalized
from embedding.dedup import overlaps
from reranker.mining import product_window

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
