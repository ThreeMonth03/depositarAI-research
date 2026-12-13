"""Emit paired scope counts for coordinator-owned first turns offline."""

import argparse
import json
import os
from pathlib import Path
import socket
import sys


class PrivateParser(argparse.ArgumentParser):
    def error(self, _message):
        self.exit(2, "Invalid coordinator scoring arguments.\n")


def probe_turns(path, controls):
    from embedding.artifacts import private_file
    from scope12.data import LABELS
    from scope12.evaluate import first_turns

    data = json.loads(private_file(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return first_turns(path, controls, split="probe")
    labels = json.loads(private_file(controls).read_text(encoding="utf-8"))
    if not (
        isinstance(data, list)
        and isinstance(labels, list)
        and len(data) == len(labels)
        and data
        and all(isinstance(query, str) and query.strip() for query in data)
        and all(label in LABELS for label in labels)
    ):
        raise ValueError("probe queries require one ordered gold label each")
    return [
        {"query": query, "label": label}
        for query, label in zip(data, labels, strict=True)
    ], 0


def head_predictor(head, origin):
    from scope12.evaluate import student
    from scope12.model_io import embed

    def predict(queries):
        vectors = embed(origin, queries, manifest=str(head["manifest"]))
        return [student(head, vector) for vector in vectors]

    return predict


def predict_rows(rows, scope, student):
    from search.api.conversation.engine import _scope_text

    from reranker.mining import product_window
    from scope12.cascade import Prediction

    predictions = []
    for start in range(0, len(rows), 16):
        product_window()
        batch = rows[start : start + 16]
        answers = student([row["query"] for row in batch])
        for row, (label, confidence) in zip(batch, answers, strict=True):
            product_window()
            baseline = scope.classify(
                _scope_text(row["query"]), initial_turn=True
            )
            predictions.append(
                Prediction(row["label"], baseline, label, confidence)
            )
    return predictions


def score(args):
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise ValueError("a loopback-only network namespace is required")
    sys.path[:0] = [
        str(Path(__file__).resolve().parents[1]),
        str(args.product),
    ]
    from embedding.artifacts import private_directory, private_file, sha256
    from reranker.mining import product_cpu
    from scope12.cascade import paired_counts
    from scope12.encoder import load_encoder
    from scope12.evaluate import first_turns, load_head, warm_scope
    from scope12.model_io import classifier, verify_product

    product_cpu(4)
    verify_product()
    bundle = private_directory(args.bundle)
    if (bundle / "encoder-receipt.json").exists():
        encoder, train = load_encoder(bundle)
        student = encoder.predict
    else:
        head, train = load_head(bundle)
        student = head_predictor(head, args.embed_origin)
    scope = classifier(args.scope_origin)
    warm_scope(scope)
    inputs = [args.heldout, *args.probe]
    if len({sha256(private_file(path)) for path, _ in inputs}) != len(inputs):
        raise ValueError("score each input once")
    heldout, later = first_turns(*args.heldout, split="holdout")
    probes = [probe_turns(path, controls) for path, controls in args.probe]
    threshold = train["threshold"]
    heldout_predictions = predict_rows(heldout, scope, student)
    batches = [
        (predict_rows(rows, scope, student), skipped)
        for rows, skipped in probes
    ]
    return {
        "heldout": {
            **paired_counts(heldout_predictions, threshold),
            "later_turns_excluded": later,
        },
        "probe": {
            **paired_counts(
                [row for rows, _ in batches for row in rows], threshold
            ),
            "later_turns_excluded": sum(skipped for _, skipped in batches),
        },
        "probe_batches": [
            {
                **paired_counts(rows, threshold),
                "later_turns_excluded": skipped,
            }
            for rows, skipped in batches
        ],
    }


def main():
    os.umask(0o077)
    parser = PrivateParser(description=__doc__)
    for name in ("bundle", "product"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--scope-origin", required=True)
    parser.add_argument("--embed-origin")
    parser.add_argument("--heldout", type=Path, nargs=2, required=True)
    parser.add_argument(
        "--probe", type=Path, nargs=2, action="append", required=True
    )
    args = parser.parse_args()
    with (
        os.fdopen(os.dup(1), "w") as output,
        os.fdopen(os.dup(2), "w") as errors,
        open(os.devnull, "wb") as quiet,
    ):
        os.dup2(quiet.fileno(), 1)
        os.dup2(quiet.fileno(), 2)
        try:
            report = score(args)
        except Exception:
            print("Coordinator scoring paused or failed.", file=errors)
            return 2
        print(json.dumps(report, sort_keys=True), file=output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
