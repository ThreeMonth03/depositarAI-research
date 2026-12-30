"""Drop every written query that asks for the same as one of our own.

Only the keeper runs this, on a machine that has our questions. The records
behind the queries need no screen: near copies of our catalog's titles never
got into the pool. Nothing here prints a question.
"""

import argparse
import json
import os
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    write_jsonl,
)
from embedding.bv5.candidates import NearTitles
from embedding.catalog import normalized


def screen(rows, private):
    """Return the queries that are far from ours in both languages."""
    exact = {normalized(text) for text in private}
    if not exact or "" in exact:
        raise ValueError("incomplete exclusion set")
    near = NearTitles(private, 0.8)
    return [
        row
        for row in rows
        if all(
            normalized(row[form]) not in exact and row[form] not in near
            for form in ("zh", "en")
        )
    ]


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="the folder of queries.jsonl"
    )
    parser.add_argument("references", type=Path, help="a query on each line")
    args = parser.parse_args()
    folder = private_directory(args.folder)
    rows = list(jsonl(folder / "queries.jsonl"))
    private = [row["query"] for row in jsonl(private_file(args.references))]
    kept = screen(rows, private)
    write_jsonl(folder / "cleared.jsonl", kept)
    print(json.dumps({"written": len(rows), "removed": len(rows) - len(kept)}))


if __name__ == "__main__":
    main()
