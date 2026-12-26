"""Rank datasets and compute the metrics of docs/PROTOCOL.md."""

import math
import random
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache

DEPTH = 50
SAMPLES = 10_000
SEED = 499
# Two equal results can differ in the last of about 16 digits, because each
# step rounds. With fewer digits, a tie stays a tie.
DIGITS = 12


def rank(ids, offsets, documents, queries):
    """Score each dataset by its best text. Ties follow the dataset ID."""
    import numpy as np

    if ids != sorted(set(ids)):
        raise ValueError("dataset IDs must be sorted and unique")
    counts = np.asarray([len(indices) for indices in offsets])
    starts = np.r_[0, counts.cumsum()[:-1]]
    flat = np.asarray([index for indices in offsets for index in indices])
    scores = np.maximum.reduceat((documents @ queries.T)[flat], starts, axis=0)
    order = np.argsort(-scores, axis=0, kind="stable")
    return [[ids[row] for row in column] for column in order.T]


def fuse(rankings, constant):
    """Combine rankings by reciprocal rank fusion with equal weights.

    The first 50 results of each count. The sums are exact, so equal ones are
    ties. Ties follow the dataset ID.
    """
    scores = defaultdict(Fraction)
    for ranking in rankings:
        for position, key in enumerate(ranking[:DEPTH], 1):
            scores[key] += Fraction(1, constant + position)
    return sorted(scores, key=lambda key: (-scores[key], key))


def dcg(grades):
    return sum(
        (2**grade - 1) / math.log2(position + 1)
        for position, grade in enumerate(grades, 1)
    )


def question_metrics(ranking, grades, targets):
    """Compute the metrics of one question. None means: not defined for it.

    A relevant dataset has a grade above 0. The targets are the datasets that
    the question was written for. Finding one counts only if it has grade 2.
    """
    ideal = dcg(sorted(grades.values(), reverse=True)[:10])
    relevant = {key for key, grade in grades.items() if grade > 0}
    found = [
        position
        for position, key in enumerate(ranking[:10], 1)
        if key in relevant
    ]
    return {
        "ndcg_at_10": dcg(grades.get(key, 0) for key in ranking[:10]) / ideal
        if relevant
        else None,
        "mrr_at_10": (1 / found[0] if found else 0.0) if relevant else None,
        "success_at_10": float(
            any(grades.get(key) == 2 for key in targets & set(ranking[:10]))
        )
        if targets
        else None,
        **{
            f"recall_at_{depth}": len(relevant.intersection(ranking[:depth]))
            / len(relevant)
            if relevant
            else None
            for depth in (20, 50)
        },
    }


def means(rows):
    """Average each metric over the questions that define it."""
    summary = {}
    for metric in rows[0]:
        values = [row[metric] for row in rows if row[metric] is not None]
        summary[metric] = {
            "n": len(values),
            "mean": round(sum(values) / len(values), DIGITS)
            if values
            else None,
        }
    return summary


@lru_cache
def draws(count):
    import numpy as np

    rng = random.Random(SEED)
    return np.asarray(
        [rng.choices(range(count), k=count) for _ in range(SAMPLES)],
        dtype=np.intp,
    )


def family_bootstrap(differences, families):
    """Resample whole families of questions.

    Both arguments map a question to its value. Every comparison on the same
    questions draws the same families.
    """
    import numpy as np

    if not differences:
        return {
            "n": 0,
            "families": 0,
            "delta": None,
            "interval_95": None,
            "p": None,
        }
    groups = defaultdict(list)
    for key in sorted(differences):
        groups[families[key]].append(differences[key])
    sums = np.asarray([math.fsum(values) for values in groups.values()])
    sizes = np.asarray([len(values) for values in groups.values()])
    sample = draws(len(groups))
    drawn = sums[sample].sum(axis=1) / sizes[sample].sum(axis=1)
    drawn = np.sort(drawn.round(DIGITS))
    below = int((drawn <= 0).sum())
    above = int((drawn >= 0).sum())
    return {
        "n": len(differences),
        "families": len(groups),
        "delta": round(sums.sum().item() / len(differences), DIGITS),
        "interval_95": [
            drawn[math.floor(0.025 * SAMPLES)].item(),
            drawn[math.ceil(0.975 * SAMPLES) - 1].item(),
        ],
        "p": min(1.0, 2 * (min(below, above) + 1) / (SAMPLES + 1)),
    }


def holm(values):
    """Correct the p-values of one group of tests with Holm's method."""
    corrected = [1.0] * len(values)
    highest = 0.0
    order = sorted(range(len(values)), key=values.__getitem__)
    for done, index in enumerate(order):
        highest = max(highest, (len(values) - done) * values[index])
        corrected[index] = min(1.0, highest)
    return corrected
