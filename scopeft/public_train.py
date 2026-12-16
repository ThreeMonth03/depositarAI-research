"""Reproduce the public-source training subset from the screened freeze."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from embedding.artifacts import jsonl, private_directory, private_file, sha256
from scopeft.fit import PUBLIC_TRAIN_SHA256, frozen_manifest

PUBLIC_SOURCES = {"catalog", "ntcir", "clinc", "dolly", "aegis", "lakera"}


def public_subset(manifest_file, screened_file):
    manifest = frozen_manifest(manifest_file)
    screened = private_file(screened_file)
    if sha256(screened) != manifest["screened_sha256"]:
        raise ValueError(
            "expected the digest-bound screened provenance ledger"
        )
    sources = {row["id"]: row["source"] for row in jsonl(screened)}
    train = private_file(manifest_file.with_name("train.jsonl"))
    if sha256(train) != manifest["splits"]["train"]["sha256"]:
        raise ValueError("expected the frozen training split")
    with train.open("rb") as raw:
        result = b"".join(
            line
            for line in raw
            if sources[json.loads(line)["id"]] in PUBLIC_SOURCES
        )
    if hashlib.sha256(result).hexdigest() != PUBLIC_TRAIN_SHA256:
        raise ValueError("unexpected public-source training digest")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("screened", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = public_subset(args.manifest, args.screened)
    path = private_directory(args.output.parent) / args.output.name
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(result)


if __name__ == "__main__":
    main()
