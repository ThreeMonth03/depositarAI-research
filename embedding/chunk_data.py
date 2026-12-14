"""Prepare serving-style chunks for the frozen B-v4 training pairs."""

import argparse
import json
import os
import tomllib
from functools import lru_cache
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from embedding.catalog import grams, normalized

RECIPE = Path(__file__).with_name("phase2b.toml")
CAP = 384
RULE = "maximum distinct normalized query grams in visible body, first tie"


def chunk_candidates(title, body, tokenizer, split, document_text):
    chunks = split(body)
    prompts = [document_text(title, chunk) for chunk in chunks]
    encoded = tokenizer(
        prompts,
        truncation=True,
        max_length=CAP,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
    )
    candidates = []
    for chunk, prompt, offsets, mask in zip(
        chunks,
        prompts,
        encoded["offset_mapping"],
        encoded["special_tokens_mask"],
        strict=True,
    ):
        end = max(
            (
                right
                for (_, right), special in zip(offsets, mask, strict=True)
                if not special
            ),
            default=0,
        )
        visible = normalized(chunk[: max(0, end - (len(prompt) - len(chunk)))])
        candidates.append((chunk, prompt, visible))
    return candidates


def select_document(doc, query_terms, candidates):
    position, (body, prompt, _) = max(
        enumerate(candidates(doc["title"], doc["text"])),
        key=lambda entry: sum(term in entry[1][2] for term in query_terms),
    )
    return {
        "id": doc["id"],
        "title": doc["title"],
        "text": body,
        "prompt": prompt,
        "chunk_index": position,
    }


def chunk_rows(rows, tokenizer, split, document_text):
    @lru_cache(maxsize=None)
    def candidates(title, body):
        return chunk_candidates(title, body, tokenizer, split, document_text)

    for row in rows:
        query = normalized(row["query"])
        query_terms = grams(query) if query else set()
        yield {
            "query": row["query"],
            "document": select_document(
                row["document"], query_terms, candidates
            ),
            "negatives": [
                select_document(doc, query_terms, candidates)
                for doc in row["negatives"]
            ],
        }


def write_recipe(path, pairs_sha256, *, pairs=None, document_tokens=CAP):
    original = RECIPE.read_text(encoding="utf-8")
    config = tomllib.loads(original)["training"]
    changes = {
        "pairs": config["pairs"] if pairs is None else pairs,
        "pairs_sha256": pairs_sha256,
        "document_tokens": document_tokens,
    }
    updated = original
    for key, value in changes.items():
        updated = updated.replace(
            f"{key} = {json.dumps(config[key])}",
            f"{key} = {json.dumps(value)}",
        )
    expected = {**config, **changes}
    if tomllib.loads(updated)["training"] != expected:
        raise ValueError("generated recipe differs from the planned settings")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(updated)


def prepare(pairs, model, output):
    from transformers import AutoTokenizer

    from search.catalog.embedding import document_text
    from search.operations.catalog.chunks import split

    original = tomllib.loads(RECIPE.read_text(encoding="utf-8"))["training"]
    source_hash = sha256(private_file(pairs))
    if source_hash != original["pairs_sha256"]:
        raise ValueError("input differs from the screened C1 training data")
    rows = list(jsonl(pairs))
    if len(rows) != original["pairs"]:
        raise ValueError("wrong C1 pair count")
    tokenizer = AutoTokenizer.from_pretrained(
        model, local_files_only=True, trust_remote_code=False
    )
    tokenizer_file = model / "tokenizer.json"
    output.mkdir(mode=0o700)
    output = private_directory(output)
    pairs_out = output / "training-chunks.jsonl"
    config_out = output / "training.toml"
    selected = list(chunk_rows(rows, tokenizer, split, document_text))
    write_jsonl(pairs_out, selected)
    prepared_hash = sha256(pairs_out)
    write_recipe(config_out, prepared_hash)
    receipt = {
        "rule": RULE,
        "document_tokens": CAP,
        "mining_document_tokens": CAP,
        "pairs": len(selected),
        "negatives": sum(len(row["negatives"]) for row in selected),
        "nonfirst_positives": sum(
            row["document"]["chunk_index"] > 0 for row in selected
        ),
        "nonfirst_negatives": sum(
            doc["chunk_index"] > 0
            for row in selected
            for doc in row["negatives"]
        ),
        "source_sha256": source_hash,
        "pairs_sha256": prepared_hash,
        "recipe_sha256": sha256(config_out),
        "tokenizer_sha256": sha256(tokenizer_file),
    }
    write_jsonl(output / "pre-fit.jsonl", [receipt])
    return receipt


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.pairs, args.model, args.output)))


if __name__ == "__main__":
    main()
