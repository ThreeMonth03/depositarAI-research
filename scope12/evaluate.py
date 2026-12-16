"""Read scope evaluation inputs and score frozen heads."""

import json
import math

from embedding.artifacts import (
    jsonl,
    private_file,
    sha256,
)
from scope12.data import LABELS
from scope12.model_io import (
    PRODUCT_REVISION,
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
