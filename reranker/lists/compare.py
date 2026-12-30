"""Compare trained models with the untrained one on lists kept out of training.

The teacher's grades say which order is better. So a gain here shows that a
model learned from the teacher, not yet that people find more.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from embedding.artifacts import private_directory
from embedding.metrics import family_bootstrap
from reranker.lists.gate import read_scores
from reranker.lists.grade import read_grades, read_lists
from reranker.lists.loss import ndcg
from reranker.settings import PRODUCT


def relevant(grades, scores, grade):
    """Count the records of a grade that the product would call relevant."""
    return sum(
        value == grade
        and score >= max(PRODUCT["floor"], max(row) - PRODUCT["margin"])
        for given, row in zip(grades, scores, strict=True)
        for value, score in zip(given, row, strict=True)
    )


def compare(lists, grades, base, scores):
    """Return the change of nDCG@10, together and for each language."""
    gains, families = {}, {}
    for row, given, before, after in zip(
        lists, grades, base, scores, strict=True
    ):
        old, new = ndcg(given, before), ndcg(given, after)
        if old is not None and new is not None:
            gains[row["id"]] = new - old
            families[row["id"]] = row["family"]
    moves = {
        row["id"]: np.subtract(after, before)
        for row, before, after in zip(lists, base, scores, strict=True)
    }
    if not gains:
        raise ValueError("no list with a good record")
    result = family_bootstrap(gains, families)
    report = {
        "lists": len(lists),
        "without a good record": len(lists) - len(gains),
        "gain in nDCG@10": result["delta"],
        "interval_95": result["interval_95"],
        "mean change of a score": float(
            np.mean(np.abs(np.concatenate([*moves.values()])))
        ),
        # The loss sees only the order, but the product drops low scores.
        "relevant": {
            f"grade {grade}": {
                "before": relevant(grades, base, grade),
                "after": relevant(grades, scores, grade),
                "of": sum(grades, []).count(grade),
            }
            for grade in (2, 0)
        },
    }
    for language in ("zh", "en"):
        ids = [row["id"] for row in lists if row["language"] == language]
        if found := [gains[key] for key in ids if key in gains]:
            report[f"gain/{language}"] = mean(found)
            # No list compares the languages, but the site does.
            report[f"shift/{language}"] = float(
                np.mean(np.concatenate([moves[key] for key in ids]))
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="the folder of lists.jsonl")
    parser.add_argument("split", choices=("choose", "test"))
    parser.add_argument("scores", type=Path, nargs="+")
    args = parser.parse_args()
    folder = private_directory(args.folder)
    lists = [row for row in read_lists(folder) if row["split"] == args.split]
    grades = read_grades(lists, folder / "grades.jsonl")
    base = read_scores(lists, folder / "scores.jsonl")
    for path in args.scores:
        result = compare(lists, grades, base, read_scores(lists, path, None))
        print(json.dumps({"scores": path.name, **result}))


if __name__ == "__main__":
    main()
