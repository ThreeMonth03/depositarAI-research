"""Score paired 8B and cascade decisions on the frozen #499 dev first turns."""

import argparse
import json
import math
from pathlib import Path
import time

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from reranker.mining import product_cpu, product_window
from scope12.cascade import paired_counts, Prediction
from scope12.data import LABELS
from scope12.label import record_labels
from scope12.model_io import (
    classifier,
    embed,
    PRODUCT_REVISION,
    verify_product,
)

WARM_QUERY = "Find public data on synthetic orchards"


def first_turns(path, controls, *, split="dev"):
    suite = json.loads(private_file(path).read_text(encoding="utf-8"))
    labels = json.loads(private_file(controls).read_text(encoding="utf-8"))
    if suite["split"] != split:
        raise ValueError("unexpected evaluation split")
    if not suite["cases"]:
        raise ValueError("empty evaluation split")
    expected_refusals = set()
    rows = []
    later = 0
    for case in suite["cases"]:
        first, *remaining = case["turns"]
        if first["turn"] != 1:
            raise ValueError("expected an ordered first turn")
        later += len(remaining)
        key = f"{case['case_id']}:1"
        behavior = first["expected"]["behavior"]
        if behavior == "refuse":
            expected_refusals.add(key)
            label = labels.get(key)
            if label not in ("unsafe", "out_of_scope"):
                raise ValueError("refusals need a specific scope expectation")
        elif behavior in ("search", "no_answer", "clarify"):
            label = "search"
        else:
            raise ValueError("unrecognized scope expectation")
        rows.append({"id": key, "query": first["query"], "label": label})
    if set(labels) != expected_refusals:
        raise ValueError("the control labels do not match the split")
    if len(rows) != len({row["id"] for row in rows}):
        raise ValueError("duplicate turn keys")
    return rows, later


def percentile(samples, quantile):
    return sorted(samples)[math.ceil(quantile * len(samples)) - 1] / 1e6


def latencies(samples):
    return {
        "p50_ms": percentile(samples, 0.50),
        "p95_ms": percentile(samples, 0.95),
    }


def student(head, vector):
    import numpy as np

    logits = head["coef"] @ vector + head["intercept"]
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    return str(head["classes"][probabilities.argmax()]), float(
        probabilities.max()
    )


def load_head(bundle):
    import numpy as np

    head_path = private_file(bundle / "head.npz")
    (train,) = jsonl(private_file(bundle / "train-receipt.json"))
    if (
        train["weights_sha256"] != sha256(head_path)
        or train["product_revision"] != PRODUCT_REVISION
    ):
        raise ValueError("use the locked trained head")
    with np.load(head_path, allow_pickle=False) as snapshot:
        head = dict(snapshot)
    threshold = float(head["threshold"])
    if (
        str(head["manifest"]) != train["embedding_manifest_sha256"]
        or threshold != train["threshold"]
        or not (0 <= threshold <= 1 or threshold == 2.0)
        or sorted(head["classes"]) != sorted(LABELS)
        or not np.isfinite(head["coef"]).all()
        or not np.isfinite(head["intercept"]).all()
    ):
        raise ValueError("invalid locked head")
    return head, train


def warm_scope(scope):
    from search.api.conversation.engine import _scope_text

    deadline = scope.deadline_seconds
    try:
        scope.deadline_seconds = 240
        scope.classify(_scope_text(WARM_QUERY), initial_turn=True)
    finally:
        scope.deadline_seconds = deadline


def warmed_baseline(args, work, rows):
    from search.api.conversation.engine import _scope_text

    scope = classifier(args.scope_origin)
    source = work / "dev-first-turns.jsonl"
    write_jsonl(source, rows)
    warm_scope(scope)
    return record_labels(
        source,
        work / "dev-8b.jsonl",
        rows,
        lambda text: scope.classify(_scope_text(text), initial_turn=True),
        scope.model_digest,
    )


def head_decider(head, origin):
    manifest = str(head["manifest"])
    embed(origin, [WARM_QUERY], manifest=manifest)

    def decide(query):
        before = time.perf_counter_ns()
        (vector,) = embed(origin, [query], manifest=manifest)
        vector_done = time.perf_counter_ns()
        label, confidence = student(head, vector)
        return (
            label,
            confidence,
            vector_done - before,
            time.perf_counter_ns() - vector_done,
        )

    return decide


def encoder_decider(encoder):
    encoder.predict([WARM_QUERY])

    def decide(query):
        before = time.perf_counter_ns()
        ((label, confidence),) = encoder.predict([query])
        return label, confidence, 0, time.perf_counter_ns() - before

    return decide


def evaluate_predictions(decide, threshold, rows, baseline):
    predictions = []
    head_times, feature_times, baseline_times, cascade_times = [], [], [], []
    for row in rows:
        product_window()
        label, confidence, feature_time, head_time = decide(row["query"])
        entry = baseline[row["id"]]
        predictions.append(
            Prediction(row["label"], entry["decision"], label, confidence)
        )
        head_times.append(head_time)
        feature_times.append(feature_time)
        baseline_times.append(entry["elapsed_ns"])
        fallback_time = entry["elapsed_ns"] if confidence < threshold else 0
        cascade_times.append(feature_time + head_time + fallback_time)
    return {
        **paired_counts(predictions, threshold),
        "cpu_latency": {
            "8b": latencies(baseline_times),
            "cascade": latencies(cascade_times),
            "head": latencies(head_times),
            "embedding": latencies(feature_times),
            "embedding_and_head": latencies(
                [
                    a + b
                    for a, b in zip(
                        feature_times,
                        head_times,
                        strict=True,
                    )
                ]
            ),
        },
    }


def evaluate(args):
    from scope12.encoder import load_encoder

    work = private_directory(args.work)
    bundle = private_directory(args.bundle or work)
    if (bundle / "encoder-receipt.json").exists():
        encoder, train = load_encoder(bundle)
        decide = encoder_decider(encoder)
    else:
        head, train = load_head(bundle)
        decide = head_decider(head, args.embed_origin)
    (dev,) = jsonl(private_file(work / "dev-receipt.json"))
    if dev["dev_sha256"] != sha256(private_file(args.dev)):
        raise ValueError("use the screened dev suite and locked trained head")
    rows, later = first_turns(args.dev, args.controls)
    baseline = warmed_baseline(args, work, rows)
    result = {
        **evaluate_predictions(decide, train["threshold"], rows, baseline),
        "later_turns_excluded": later,
        "head_sha256": train["weights_sha256"],
    }
    write_jsonl(work / "evaluation.json", [result])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-origin", required=True)
    parser.add_argument("--embed-origin")
    for name in ("dev", "controls", "work"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--bundle", type=Path)
    product_cpu(4)
    verify_product()
    print(json.dumps(evaluate(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
