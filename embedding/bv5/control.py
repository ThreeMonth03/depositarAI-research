"""Bring Arm R of the first round into the row format of this round.

Arm R is the control: ready-made question sets with one hard negative for each
question. Texts go through the same product functions as B-v5.
"""

import argparse
from pathlib import Path

from search.catalog.errors import UnsafeQuery
from search.catalog.query import normalize_query

from embedding.artifacts import jsonl, sha256, write_jsonl
from embedding.catalog import clean, normalized


def convert(row, index):
    """Return the new row, or None if the product refuses the query."""
    try:
        query = normalize_query(row["query"])
    except UnsafeQuery:
        return None
    space = f"{row['source']}/{row['language']}"

    def document(doc):
        return {
            "id": doc["id"],
            "family": f"{space}/{normalized(doc['entity'])}",
            "title": clean(doc["title"]),
            "text": clean(doc["text"]),
        }

    return {
        "id": f"arm-r-{index}",
        "source": row["source"],
        "language": row["language"],
        "query": query,
        "document": document(row["document"]),
        "negatives": [document(doc) for doc in row["negatives"]],
        "known": sorted({row["document"]["id"], *row["excluded"]}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path, help="training-r1.jsonl")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [convert(row, i) for i, row in enumerate(jsonl(args.rows))]
    kept = [row for row in rows if row]
    write_jsonl(args.output, kept)
    print(len(rows), "rows,", len(kept), "kept", sha256(args.output))


if __name__ == "__main__":
    main()
