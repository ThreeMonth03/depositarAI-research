"""Collect the public records that the lists are searched in.

Each record gets the texts that the product would make of it: the fields of
the keyword search, the chunks for the vectors and the passage that goes to
the reranker. The titles of our own catalog only keep near copies out.
"""

import argparse
import json
import os
import re
import unicodedata
import uuid
from collections import Counter
from pathlib import Path

from search.catalog.metadata import MetadataError
from search.catalog.resources import (
    MAX_COLUMN_CHARS,
    MAX_COLUMN_TOTAL_CHARS,
    MAX_COLUMNS,
)
from search.operations.catalog import chunks
from search.reranker.contract import passage

from embedding.artifacts import jsonl, private_directory, sha256, write_jsonl
from embedding.bv5 import candidates, documents, sources
from embedding.bv5.fetch import CONFIG, pinned
from embedding.bv5.sampling import family, in_language, key
from embedding.prompts import document_prompt
from reranker.lists.settings import POOL, QUERIES


def columns(source, record):
    """Read the column names, which only the Taiwanese portal describes.

    Some publishers wrote a sentence there. Its long parts are left out.
    """
    if source != "taiwan":
        return []
    text = " ".join(file["description"] for file in record["files"])
    found, room = [], MAX_COLUMN_TOTAL_CHARS
    for name in re.split(r"[、,;\s]+", unicodedata.normalize("NFKC", text)):
        room -= len(name)
        if room < 0 or len(found) == MAX_COLUMNS:
            break
        if 0 < len(name) <= MAX_COLUMN_CHARS and name.isprintable():
            found.append(name)
    return [name for name in dict.fromkeys(found) if "@" not in name]


def context(corpus, names):
    """Show the columns of a CSV file as the product does.

    Our sources have no file names and no text of PDF files.
    """
    if not names or "CSV" not in corpus["resource_formats"]:
        return []
    file = str(uuid.uuid5(uuid.NAMESPACE_URL, corpus["url"]))
    return [
        {
            "resource_id": file,
            "name": "",
            "format": "CSV",
            "url": "/".join([corpus["url"], "resource", file]),
            "columns": names,
            "excerpt": "",
        }
    ]


def refusal(source, record, blocked, dropped):
    """Name the first rule that keeps a record out of the pool."""
    if f"{source}/{record['id']}" in dropped:
        return "dropped from B-v5"
    if documents.personal(documents.full_text(record)):
        return "personal data"
    if record["title"] in blocked:
        return "excluded title"
    return None


def entry(source, record):
    """Return the row of a record and the texts for its vectors."""
    corpus, fields = documents.index_fields(source, record)
    names = columns(source, record)
    language = CONFIG["sources"][source]["language"]
    notes = fields["notes"]
    text = passage({**fields, "resource_context": context(corpus, names)})
    title, parts = fields["title"], chunks.split(fields["content"])
    return {
        "id": f"{source}/{record['id']}",
        "source": source,
        "language": language,
        "family": family(source, record["title"]),
        "publisher": candidates.publisher(source, record),
        "organization": fields["organization_title"],
        "license": record["license"],
        "title": title,
        "important": fields["important_content"],
        "content": fields["content"],
        "notes": notes,
        "tags": fields["tags"],
        "columns": names,
        "formats": fields["resource_formats"],
        "passage": text,
        "chunks": len(parts),
        "usable": len(notes) >= QUERIES["minimum"][source]
        and in_language(notes, language),
    }, [document_prompt({"title": title, "text": part}) for part in parts]


def collect(source, records, blocked, dropped, counts):
    """Take the records in a random order that is the same everywhere."""
    families, publishers, seen = Counter(), Counter(), set()
    for record in sorted(records, key=lambda row: key("lists", row["id"])):
        counts[source, "all"] += 1
        group = family(source, record["title"])
        owner = candidates.publisher(source, record)
        if families[group] == POOL["family"]:
            reason = "long series"
        elif publishers[owner] == POOL["publisher"]:
            reason = "large publisher"
        else:
            reason = refusal(source, record, blocked, dropped)
        if reason is None:
            try:
                row, texts = entry(source, record)
            except MetadataError:
                reason = "not accepted by the product"
            else:
                reason = "same passage" if row["passage"] in seen else None
        counts[source, reason or "kept"] += 1
        if reason is None:
            seen.add(row["passage"])
            families[group] += 1
            publishers[owner] += 1
            counts[source, "usable for a query"] += row["usable"]
            yield row, texts


def read(root, source, excluded):
    if source == "datagov":
        rows = sources.datagov(pinned(root, "ntcir-e.jsonl.bz2"))
    else:
        rows = jsonl(pinned(root, f"{source}.jsonl.gz"))
    return [row for row in rows if row["id"] not in excluded]


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="files of the release b-v5")
    parser.add_argument("output", type=Path, help="a folder, mode 700")
    args = parser.parse_args()
    folder = private_directory(args.output)
    excluded, blocked = candidates.excluded(args.root)
    dropped = set(pinned(args.root, "dropped.txt").read_text().split())
    counts, texts = Counter(), []

    def rows():
        for source in QUERIES["accepted"]:
            records = read(args.root, source, excluded)
            for row, parts in collect(
                source, records, blocked, dropped, counts
            ):
                texts.extend(parts)
                yield row

    write_jsonl(folder / "pool.jsonl", rows())
    # The input of embedding.encode, in the order of the records.
    write_jsonl(folder / "texts.json", [texts])
    for (source, reason), count in sorted(counts.items()):
        print(json.dumps([source, reason, count], ensure_ascii=False))
    print(
        json.dumps(
            {
                name: sha256(folder / name)
                for name in ("pool.jsonl", "texts.json")
            }
        )
    )


if __name__ == "__main__":
    main()
