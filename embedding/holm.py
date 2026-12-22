"""Correct the p-values of all secondary comparisons with Holm's method.

A group can span several question sets, so this program reads all results of
embedding.score that belong to the report. It prints one line for each
comparison that has a group.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from embedding.metrics import holm

FIELDS = ("a", "b", "n", "families", "delta", "interval_95", "p")


def correct(results):
    groups = defaultdict(list)
    for result in results:
        if result["descriptive"]:
            raise ValueError("a descriptive result can't be tested")
        for comparison in result["comparisons"]:
            if comparison["group"] and comparison["p"] is not None:
                groups[comparison["group"]].append(
                    {
                        "group": comparison["group"],
                        "set": result["set"]["name"],
                        **{field: comparison[field] for field in FIELDS},
                    }
                )
    for tests in groups.values():
        corrected = holm([test["p"] for test in tests])
        for test, value in zip(tests, corrected, strict=True):
            yield {**test, "tests": len(tests), "p_holm": value}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    results = [json.loads(path.read_text("utf-8")) for path in args.results]
    for line in correct(results):
        print(json.dumps(line))


if __name__ == "__main__":
    main()
