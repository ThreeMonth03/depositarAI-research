"""Filter on product CPU or check a coordinator-supplied question file."""

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    product_window,
    settings,
    write_jsonl,
)
from embedding.catalog import grams, newest, normalized, similar


def question_texts(data, expected):
    if isinstance(data, dict):
        if expected is not None and data.get("split") != expected:
            return None
        cases = data.get("cases")
        if not isinstance(cases, list):
            return None
        turns = []
        for case in cases:
            if not isinstance(case, dict) or not isinstance(
                case.get("turns"), list
            ):
                return None
            turns.extend(case["turns"])
        return [
            turn.get("query") if isinstance(turn, dict) else None
            for turn in turns
        ]
    return data if expected is None and isinstance(data, list) else None


def questions(path, expected=None):
    """Read a JSON question array or a cases/turns/query object."""
    try:
        data = json.loads(private_file(path).read_text(encoding="utf-8"))
        texts = question_texts(data, expected)
    except (OSError, ValueError, RecursionError):
        texts = None
    if not texts or not all(
        isinstance(text, str) and normalized(text) for text in texts
    ):
        raise ValueError("Invalid questions file.")
    return texts


class Lexical:
    def __init__(self, references, threshold):
        self.keys = {normalized(value) for value in references}
        self.keys.discard("")
        self.references = sorted(
            ((len(g), g) for g in map(grams, self.keys) if len(g) > 1),
            key=lambda pair: pair[0],
        )
        self.threshold = threshold

    def matches(self, text):
        key = normalized(text)
        if key in self.keys:
            return True
        if len(key) < 4:
            return False
        candidate = grams(key)
        size = len(candidate)
        low = size * self.threshold
        high = size / self.threshold
        return any(
            similar(candidate, reference, self.threshold)
            for n, reference in self.references
            if low <= n <= high
        )


def cpu_encoder(model_path, threads=8):
    import numpy as np
    import openvino as ov
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False
    )
    xml = next((model_path / "openvino").glob("*.xml"))
    model = ov.Core().compile_model(
        xml, "CPU", {"INFERENCE_NUM_THREADS": threads, "NUM_STREAMS": 1}
    )
    names = {entry.any_name for entry in model.inputs}

    cache = {}

    def batch_encode(texts):
        data = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=112,
            return_tensors="np",
        )
        data = {key: value for key, value in data.items() if key in names}
        vectors = model(data)[0]
        if vectors.ndim == 3:
            vectors = vectors[:, 0]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or (norms <= 0).any():
            raise ValueError("invalid CPU vectors")
        return vectors / norms

    def encode(texts):
        pending = list(
            dict.fromkeys(text for text in texts if text not in cache)
        )
        if pending:
            cache.update(zip(pending, batch_encode(pending), strict=True))
        return np.stack([cache[text] for text in texts])

    return encode


def overlaps(
    texts, refs, encode, lexical_limit, semantic_limit, *, check=product_window
):
    import numpy as np

    lexical = Lexical(refs, lexical_limit)
    texts = sorted({text for text in texts if normalized(text)})
    too_close = {text for text in texts if lexical.matches(text)}
    remaining = sorted(
        (text for text in texts if text not in too_close), key=len
    )
    if not remaining:
        return too_close
    anchors = []
    for i in range(0, len(refs), 32):
        check()
        anchors.append(encode(refs[i : i + 32]))
    anchors = np.concatenate(anchors)
    for idx in range(0, len(remaining), 32):
        check()
        batch = remaining[idx : idx + 32]
        scores = (encode(batch) @ anchors.T).max(axis=1)
        too_close.update(
            text
            for text, score in zip(batch, scores, strict=True)
            if score >= semantic_limit
        )
    return too_close


def pair_documents(item):
    return (item["document"], *item.get("negatives", []))


def fields(item):
    yield item["query"]
    for doc in pair_documents(item):
        yield doc["title"]
        yield doc["text"]
        if doc.get("description"):
            yield doc["description"]
        for line in doc["text"].splitlines():
            label, _, value = line.partition(": ")
            if label in {"keywords", "tags"}:
                yield from value.split(" | ")


def run(args):
    product_window()
    os.nice(19)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])
    rows = list(jsonl(private_file(args.pairs)))
    if not rows:
        raise ValueError("no training rows")
    conf = settings()
    evaluation = questions(
        args.questions, "dev" if args.dev or args.snapshot else None
    )
    encode = cpu_encoder(args.cpu_model)
    hits = overlaps(
        (text for row in rows for text in fields(row)),
        evaluation,
        encode,
        conf["lexical_threshold"],
        conf["semantic_threshold"],
    )
    matched = [any(text in hits for text in fields(row)) for row in rows]
    counts = {
        "input_pairs": len(rows),
        "questions": len(evaluation),
        "development_or_heldout_overlap": sum(matched),
    }
    mirrors = [False] * len(rows)
    if args.snapshot:
        mirrors = newest_mirrors(rows, args.snapshot, counts, encode, conf)
    if args.output:
        kept = [
            row
            for row, match, mirror in zip(rows, matched, mirrors, strict=True)
            if not match and not mirror
        ]
        output = private_directory(args.output.parent) / args.output.name
        write_jsonl(output, kept)
        counts["retained_pairs"] = len(kept)
    return counts


def newest_mirrors(
    rows, snapshot, counts, encode, conf, *, check=product_window, id_prefix=""
):
    reference = newest(jsonl(private_file(snapshot)), conf["holdout_size"])
    ids = {id_prefix + entry[0] for entry in reference}
    blocked = set()
    pairs = [
        [
            (doc["id"], doc["title"], doc.get("description") or doc["text"])
            for doc in pair_documents(row)
        ]
        for row in rows
    ]
    for column in (1, 2):
        refs = [entry[column] for entry in reference if entry[column]]
        if refs:
            values = (doc[column] for pair in pairs for doc in pair)
            blocked |= overlaps(
                values,
                refs,
                encode,
                conf["lexical_threshold"],
                conf["mirror_threshold"],
                check=check,
            )
    mirrors = [
        any(
            key in ids or title in blocked or body in blocked
            for key, title, body in pair
        )
        for pair in pairs
    ]
    counts.update(
        newest_datasets=len(reference),
        newest_overlap=sum(mirrors),
    )
    return mirrors


class PrivateArgumentParser(argparse.ArgumentParser):
    def error(self, _message):
        self.exit(2, "Invalid overlap check arguments.\n")


def main():
    parser = PrivateArgumentParser(prog="embedding.dedup", description=__doc__)
    for flag in ("pairs", "questions", "cpu-model"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dev", action="store_true", help="require dev split")
    args = parser.parse_args()
    if args.snapshot and not args.output:
        parser.error("snapshot filtering requires output")
    try:
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            counts = run(args)
    # The error text could quote a private question.
    except Exception:  # noqa: BLE001
        print("Private overlap check failed.", file=sys.stderr)
        return 2
    print(json.dumps(counts, sort_keys=True))
    return int(
        not args.output and bool(counts["development_or_heldout_overlap"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
