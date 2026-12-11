"""Build Arm B v4 by removing reviewed positives and mined negatives."""

import argparse
import json
import unicodedata
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)

CJK_NAMES = (
    "CJK",
    "IDEOGRAPHIC",
    "HIRAGANA",
    "KATAKANA",
    "HENTAIGANA",
    "HANGUL",
    "BOPOMOFO",
)


def title_tokens(text: str) -> set[str]:
    """Fold case and width, keeping CJK characters and other words."""
    tokens = set()
    word = []
    for char in unicodedata.normalize("NFKC", text).casefold():
        alphanumeric = char.isalnum()
        cjk = alphanumeric and unicodedata.name(char, "").startswith(CJK_NAMES)
        mark = word and unicodedata.category(char).startswith("M")
        if not cjk and (alphanumeric or mark):
            word.append(char)
            continue
        if word:
            tokens.add("".join(word))
            word.clear()
        if cjk:
            tokens.add(char)
    if word:
        tokens.add("".join(word))
    return tokens


def filter_negatives(pair: dict) -> dict:
    """Apply the title and tag rules without changing the positive."""
    negatives = pair.get("negatives", [])
    if not negatives:
        return pair
    kind = pair.get("query_kind")
    if kind == "tags":
        return {**pair, "negatives": []}
    if kind != "title" or not (query := title_tokens(pair["query"])):
        return pair
    return {
        **pair,
        "negatives": [
            doc for doc in negatives if not query <= title_tokens(doc["title"])
        ],
    }


def bad_positive_rows(
    pairs: list[dict], key: Path, arbitration: Path
) -> set[int]:
    """Resolve the reviewed positives to zero-based positions in v3."""
    review = json.loads(arbitration.read_text(encoding="utf-8"))
    bad_ids = set(review["agreed_bad_positive"])
    selected = [row for row in jsonl(key) if row["id"] in bad_ids]
    if (
        len(selected) != len(bad_ids)
        or {row["id"] for row in selected} != bad_ids
    ):
        raise ValueError("reviewed positives do not match the blind-check key")
    positions = set()
    for selection in selected:
        index = selection["row"]
        if type(index) is not int or not 0 <= index < len(pairs):
            raise ValueError("reviewed positive is outside the training set")
        if index in positions or pairs[index]["source"] != selection["source"]:
            raise ValueError(
                "reviewed positive does not match its training row"
            )
        positions.add(index)
    return positions


def counts(pairs: list[dict]) -> dict[str, int]:
    sizes = [len(pair.get("negatives", [])) for pair in pairs]
    return {
        "pairs": len(pairs),
        "pairs_with_negatives": sum(size > 0 for size in sizes),
        "negatives": sum(sizes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--blind-key", type=Path, required=True)
    parser.add_argument("--arbitration", type=Path, required=True)
    args = parser.parse_args()
    inputs = [
        private_file(path)
        for path in (args.pairs, args.blind_key, args.arbitration)
    ]
    pairs_path, key, arbitration = inputs
    output = private_directory(args.output.parent) / args.output.name
    if output.resolve() in {path.resolve() for path in inputs}:
        parser.error("output must be distinct from the inputs")
    # The blind-check key refers to positions in this exact input.
    if sha256(pairs_path) != args.input_sha256:
        parser.error("training input checksum mismatch")
    pairs = list(jsonl(pairs_path))
    dropped = bad_positive_rows(pairs, key, arbitration)
    kept = [
        filter_negatives(pair)
        for index, pair in enumerate(pairs)
        if index not in dropped
    ]
    summary = {"before": counts(pairs), "after": counts(kept)}
    write_jsonl(output, kept)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
