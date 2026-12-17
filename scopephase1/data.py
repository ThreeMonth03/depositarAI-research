"""Build and freeze the scope fine-tuning input manifest."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from embedding.artifacts import private_directory, sha256, write_jsonl
from scopephase1.screen import candidate_vectors, dev_vectors, screen
from scopephase1.sources import construct


def build(inputs, work):
    rows = construct(inputs)
    output = work / "constructed.jsonl"
    write_jsonl(output, rows)
    return {
        "constructed_sha256": sha256(output),
        "labels": Counter(row["construction"] for row in rows),
        "sources": Counter(row["source"] for row in rows),
        "languages": Counter(row["language"] for row in rows),
        "families": Counter(row["question_family"] for row in rows),
    }


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    parameters = {
        "build": ("inputs",),
        "candidates": ("groups", "model"),
        "references": ("dev", "model", "prior"),
        "freeze": ("groups", "dev", "candidate-dir", "prior"),
    }
    for name, paths in parameters.items():
        command = commands.add_parser(name)
        command.add_argument("--work", required=True, type=Path)
        for path in paths:
            command.add_argument(f"--{path}", required=True, type=Path)
    return parser.parse_args()


def main():
    args = arguments()
    os.umask(0o077)
    work = private_directory(args.work)
    match args.command:
        case "build":
            result = build(private_directory(args.inputs), work)
        case "candidates":
            result = candidate_vectors(args.groups, args.model, work, 4)
        case "references":
            result = dev_vectors(args.dev, args.model, args.prior, work)
        case "freeze":
            result = screen(
                args.groups, args.dev, work, args.candidate_dir, args.prior
            )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
