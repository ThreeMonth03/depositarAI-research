"""Fit the Option (a) logistic regression after screening and blind review."""

import argparse
from collections import Counter
from itertools import combinations
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    settings,
    sha256,
    write_jsonl,
)
from embedding.catalog import grams, normalized, similar
from reranker.mining import product_cpu, product_window
from scope12.cascade import locked_threshold, Prediction, scores
from scope12.data import LABELS
from scope12.label import card_id, read_progress, resolve
from scope12.model_io import (
    embed,
    PRODUCT_REVISION,
    REVIEW_MODELS,
    verify_product,
)
from scope12.overlap import group, load_rows

SEED = 12122026


def checked_drops(groups, path, rows):
    (receipt,) = jsonl(private_file(path))
    drops = receipt["drop_ids"]
    counts = receipt["counts"]
    if (
        receipt["input_sha256"] != sha256(groups)
        or len(drops) != len(set(drops))
        or not set(drops).issubset({row["id"] for row in rows})
        or counts["input_rows"] != len(rows)
        or counts["union_dropped"] != len(drops)
    ):
        raise ValueError("the coordinator receipt does not match the groups")
    return set(drops), counts


def labelled(groups, drop_path, work):
    from search.model_policy import SCOPE_MODEL_DIGEST

    rows = load_rows(groups)
    drops, drop_counts = checked_drops(groups, drop_path, rows)
    teacher = read_progress(
        work / "teacher.jsonl", sha256(groups), SCOPE_MODEL_DIGEST
    )
    if set(teacher) != {row["id"] for row in rows}:
        raise ValueError("incomplete teacher decisions")
    disputes = {
        card_id(row)
        for row in rows
        if teacher[row["id"]]["decision"] != row["construction"]
    }
    blind_digest = sha256(private_file(work / "blind.jsonl"))
    judges = [
        read_progress(
            work / f"review-{name.partition(':')[0]}.jsonl",
            blind_digest,
            digest,
        )
        for name, digest in REVIEW_MODELS.items()
    ]
    if any(set(judge) != disputes for judge in judges):
        raise ValueError("incomplete blind review decisions")
    labels, review_counts = resolve(rows, teacher, judges)
    labels = [row for row in labels if row["id"] not in drops]
    if {row["label"] for row in labels} != set(LABELS):
        raise ValueError("screened data must cover every label")
    return (
        labels,
        teacher,
        {"review": review_counts, "coordinator": drop_counts},
    )


def families(rows):
    """Group source families and lexical near-duplicates before splitting."""
    roots = {group(row): group(row) for row in rows}
    threshold = settings()["lexical_threshold"]

    def root(key):
        while roots[key] != key:
            key = roots[key]
        return key

    annotated = [(group(row), grams(normalized(row["query"]))) for row in rows]
    for (left, left_grams), (right, right_grams) in combinations(annotated, 2):
        a, b = root(left), root(right)
        if a != b and similar(left_grams, right_grams, threshold):
            roots[max(a, b)] = min(a, b)
    return ["/".join(root(group(row))) for row in rows]


def partition(rows):
    from sklearn.model_selection import StratifiedGroupKFold

    labels = [row["label"] for row in rows]
    groups = families(rows)
    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=SEED
    )
    for train, cal in splitter.split(labels, labels, groups):
        if all(
            {labels[i] for i in split} == set(LABELS) for split in (train, cal)
        ):
            return train, cal
    raise ValueError("disjoint train and calibration need all three labels")


def private_npz(path, **arrays):
    import numpy as np

    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            np.savez(temporary, **arrays)
            temporary.flush()
            os.fchmod(temporary.fileno(), 0o600)
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)


def vectors(origin, rows, manifest):
    import numpy as np

    result = []
    for i in range(0, len(rows), 16):
        product_window()
        result.extend(
            embed(
                origin,
                [row["query"] for row in rows[i : i + 16]],
                manifest=manifest,
            )
        )
    array = np.array(result, dtype=np.float64)
    if not np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError("product returned non-unit query vectors")
    return array


def train(args):
    from search.catalog import embedding
    from sklearn.linear_model import LogisticRegression
    import numpy as np

    work = private_directory(args.work)
    bulk = private_directory(args.bulk)
    rows, teacher, counts = labelled(args.groups, args.drops, work)
    manifest = (
        embedding.MODEL_DIGEST
        if args.embedding == "base"
        else embedding.C1_MODEL_DIGEST
    )
    train_idx, cal_idx = partition(rows)
    array = vectors(args.origin, rows, manifest)
    labels = np.array([row["label"] for row in rows])
    model = LogisticRegression(C=10, class_weight="balanced", max_iter=1000)
    model.fit(array[train_idx], labels[train_idx])
    prob = model.predict_proba(array[cal_idx])
    predicted = [
        Prediction(
            labels[i],
            teacher[rows[i]["id"]]["decision"],
            model.classes_[p.argmax()],
            float(p.max()),
        )
        for i, p in zip(cal_idx, prob, strict=True)
    ]
    threshold = locked_threshold(predicted)
    private_npz(
        bulk / "vectors.npz", vectors=array, ids=[row["id"] for row in rows]
    )
    private_npz(
        work / "head.npz",
        classes=model.classes_,
        coef=model.coef_,
        intercept=model.intercept_,
        threshold=threshold,
        manifest=manifest,
    )
    write_jsonl(work / "prepared.jsonl", rows)
    report = {
        **counts,
        "train": dict(Counter(labels[train_idx])),
        "calibration": dict(Counter(labels[cal_idx])),
        "calibration_baseline": scores(
            predicted, [p.baseline for p in predicted]
        ),
        "calibration_cascade": scores(
            predicted, [p.decision(threshold) for p in predicted]
        ),
        "calibration_classifier_count": sum(
            p.confidence >= threshold for p in predicted
        ),
        "threshold": threshold,
        "product_revision": PRODUCT_REVISION,
        "embedding_manifest_sha256": manifest,
        "groups_sha256": sha256(args.groups),
        "drops_sha256": sha256(args.drops),
        "data_sha256": sha256(work / "prepared.jsonl"),
        "weights_sha256": sha256(work / "head.npz"),
        "vectors_sha256": sha256(bulk / "vectors.npz"),
    }
    write_jsonl(work / "train-receipt.json", [report])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--embedding", choices=("base", "c1"), required=True)
    for name in ("groups", "drops", "work", "bulk"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    product_cpu(4)
    verify_product()
    print(json.dumps(train(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
