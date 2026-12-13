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
from scope12.cascade import Prediction, scores
from scope12.label import record_labels
from scope12.model_io import (
    classifier,
    embed,
    PRODUCT_REVISION,
    verify_product,
)


def first_turns(path, controls):
    suite = json.loads(private_file(path).read_text(encoding="utf-8"))
    labels = json.loads(private_file(controls).read_text(encoding="utf-8"))
    if suite["split"] != "dev":
        raise ValueError("use the development split")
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
            raise ValueError("unrecognized dev scope expectation")
        rows.append({"id": key, "query": first["query"], "label": label})
    if set(labels) != expected_refusals:
        raise ValueError("the control labels do not match the dev split")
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


def warmed_baseline(args, work, rows):
    from search.api.conversation.engine import _scope_text

    scope = classifier(args.scope_origin)
    source = work / "dev-first-turns.jsonl"
    write_jsonl(source, rows)
    scope.classify(
        _scope_text("Find public data on synthetic orchards"),
        initial_turn=True,
    )
    return record_labels(
        source,
        work / "dev-8b.jsonl",
        rows,
        lambda text: scope.classify(_scope_text(text), initial_turn=True),
        scope.model_digest,
    )


def evaluate_predictions(args, head, rows, baseline):
    threshold = float(head["threshold"])
    manifest = str(head["manifest"])
    embed(
        args.embed_origin,
        ["Find public data on synthetic orchards"],
        manifest=manifest,
    )
    predictions = []
    head_times, feature_times, baseline_times, cascade_times = [], [], [], []
    for row in rows:
        product_window()
        before = time.perf_counter_ns()
        (vector,) = embed(args.embed_origin, [row["query"]], manifest=manifest)
        vector_done = time.perf_counter_ns()
        label, confidence = student(head, vector)
        head_time = time.perf_counter_ns() - vector_done
        feature_time = vector_done - before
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
        "8b": scores(predictions, [p.baseline for p in predictions]),
        "cascade": scores(
            predictions, [p.decision(threshold) for p in predictions]
        ),
        "classifier_turns": sum(
            p.confidence >= threshold for p in predictions
        ),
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
    import numpy as np

    work = private_directory(args.work)
    head_path = private_file(work / "head.npz")
    (train,) = jsonl(private_file(work / "train-receipt.json"))
    (dev,) = jsonl(private_file(work / "dev-receipt.json"))
    if (
        train["weights_sha256"] != sha256(head_path)
        or train["product_revision"] != PRODUCT_REVISION
        or dev["dev_sha256"] != sha256(private_file(args.dev))
    ):
        raise ValueError("use the screened dev suite and locked trained head")
    rows, later = first_turns(args.dev, args.controls)
    baseline = warmed_baseline(args, work, rows)
    with np.load(head_path, allow_pickle=False) as snapshot:
        head = dict(snapshot)
    if str(head["manifest"]) != train["embedding_manifest_sha256"]:
        raise ValueError("embedding manifest mismatch")
    result = {
        **evaluate_predictions(args, head, rows, baseline),
        "later_turns_excluded": later,
        "head_sha256": train["weights_sha256"],
    }
    write_jsonl(work / "evaluation.json", [result])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for origin in ("scope-origin", "embed-origin"):
        parser.add_argument(f"--{origin}", required=True)
    for name in ("dev", "controls", "work"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    product_cpu(4)
    verify_product()
    print(json.dumps(evaluate(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
