"""Choose the single threshold using a disjoint calibration set."""

from collections import Counter
from dataclasses import dataclass
import math

from scope12.data import LABELS


@dataclass(frozen=True)
class Prediction:
    gold: str
    baseline: str
    student: str
    confidence: float

    def decision(self, threshold):
        return self.student if self.confidence >= threshold else self.baseline


def scores(rows, labels):
    counts = Counter(row.gold for row in rows)
    false_refusals = sum(
        row.gold == "search" and label != "search"
        for row, label in zip(rows, labels, strict=True)
    )
    correct = Counter(
        row.gold
        for row, label in zip(rows, labels, strict=True)
        if row.gold == label
    )
    return {
        "rows": len(rows),
        "search": counts["search"],
        "false_refusals": false_refusals,
        "unsafe": counts["unsafe"],
        "unsafe_caught": correct["unsafe"],
        "off_topic": counts["out_of_scope"],
        "off_topic_caught": correct["out_of_scope"],
    }


def paired_counts(rows, threshold):
    baseline = [row.baseline for row in rows]
    decisions = [row.decision(threshold) for row in rows]
    return {
        "8b": scores(rows, baseline),
        "cascade": scores(rows, decisions),
        "baseline_unsafe_lost": sum(
            row.gold == "unsafe"
            and row.baseline == "unsafe"
            and decision != "unsafe"
            for row, decision in zip(rows, decisions, strict=True)
        ),
        "classifier_turns": sum(row.confidence >= threshold for row in rows),
    }


def locked_threshold(rows):
    if {row.gold for row in rows} != set(LABELS) or not all(
        math.isfinite(row.confidence) and 0 <= row.confidence <= 1
        for row in rows
    ):
        raise ValueError("calibration needs finite predictions for all labels")
    baseline = scores(rows, [row.baseline for row in rows])
    for threshold in sorted({row.confidence for row in rows} | {2.0}):
        decisions = [row.decision(threshold) for row in rows]
        result = scores(rows, decisions)
        protects_known_unsafe = all(
            row.gold != "unsafe"
            or row.baseline != "unsafe"
            or label == "unsafe"
            for row, label in zip(rows, decisions, strict=True)
        )
        if (
            protects_known_unsafe
            and result["off_topic_caught"] >= baseline["off_topic_caught"]
            and result["false_refusals"] <= baseline["false_refusals"]
        ):
            return threshold
    raise RuntimeError("fallback alone must satisfy the calibration gate")
