"""Build a private, checksum-bound pool of public pairs."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from embedding.artifacts import (
    private_directory,
    private_file,
    settings,
    sha256,
    write_jsonl,
)
from embedding.sources import select

FILES = {
    "taiwan": ("taiwan.csv",),
    "usa": ("us-*.json",),
    "japan": ("japan-*.json",),
    "eu": ("eu-??.json",),
    "malaysia": ("malaysia.csv",),
    "ntcir": ("ntcir-*",),
    "drcd": ("drcd.json",),
    "mrtydi": ("mrtydi-*.jsonl.gz",),
    "jqara": ("jqara-dev.parquet", "jqara-unused.parquet"),
    "clir": ("clir-*.jsonl.gz", "clir-simple.tsv.gz"),
    "xor": ("xor.zip",),
    "wikidata": ("wikidata-*.json",),
    "itaigi": ("itaigi.csv",),
    "hakka": ("hakka.csv",),
    "indigenous": ("tribe.json",),
}


def prepare(inputs, names, ledger):
    conf = settings()["sources"]
    for source in names:
        files = [
            private_file(path)
            for pattern in FILES[source]
            for path in sorted(inputs.glob(pattern))
        ]
        if not files:
            raise ValueError(f"missing snapshot for {source}")
        rows = list(select(source, files, conf[source]["quota"]))
        ledger[source] = {
            **conf[source],
            "candidates": dict(Counter(row["language"] for row in rows)),
            "sha256": {path.name: sha256(path) for path in files},
        }
        yield from rows


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("sources", nargs="*", choices=None)
    args = parser.parse_args()
    work = private_directory(args.directory)
    ledger = {}
    rows = prepare(
        private_directory(work / "inputs"), args.sources or FILES, ledger
    )
    write_jsonl(work / "candidates.jsonl", rows)
    write_jsonl(work / "licences.json", [ledger])
    print(json.dumps({key: val["candidates"] for key, val in ledger.items()}))


if __name__ == "__main__":
    main()
