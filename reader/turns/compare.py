"""Add up the judgements of a model, and compare two models."""

import random
from collections import Counter

ROUNDS = 10_000


def totals(found):
    """Add up the judgements of a model."""
    groups = Counter(row["group"] for row in found.values())
    right = Counter(row["group"] for row in found.values() if row["right"])
    return {
        "turns": len(found),
        "right": sum(right.values()),
        "right by group": {
            name: f"{right[name]} of {many}" for name, many in groups.items()
        },
        "conditions added": sum(row["added"] for row in found.values()),
        "conditions lost": sum(row["lost"] for row in found.values()),
        "differences": Counter(
            name for row in found.values() for name in row["differ"]
        ),
    }


def compared(found, other):
    """Count the turns that only one of two models reads right.

    :raises ValueError: if the two didn't read the same turns.
    """
    if found.keys() != other.keys():
        raise ValueError("the two scores are of different turns")
    pairs = Counter(
        (row["right"], other[name]["right"]) for name, row in found.items()
    )
    return {
        "repaired": pairs[True, False],
        "broken": pairs[False, True],
        "chance": chance(found, other),
    }


def chance(found, other):
    """Return how often mere chance gives a difference as large as this.

    Each round swaps the two models in half of the families at random. The
    turns of a family are swapped together, since they are alike.
    """
    gains = Counter()
    for name, row in found.items():
        gains[row["family"]] += row["right"] - other[name]["right"]
    rng, seen = random.Random(0), abs(sum(gains.values()))
    steps = [gain for gain in gains.values() if gain]
    as_large = sum(
        abs(sum(rng.choice((gain, -gain)) for gain in steps)) >= seen
        for _ in range(ROUNDS)
    )
    return round((as_large + 1) / (ROUNDS + 1), 4)
