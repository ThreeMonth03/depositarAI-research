"""Correct the p-values of all comparisons with Holm's method.

final.toml names all result files of the report with their question set, and
the comparisons of each group. This program reads the files from one folder.
It stops if a file is missing, or if it has another set or other comparisons.
"""

import argparse
import json
import tomllib
from pathlib import Path

from embedding.metrics import holm

FINAL = Path(__file__).with_name("final.toml")
FIELDS = ("a", "b", "n", "families", "delta", "interval_95", "p")


def planned(groups, name):
    """List the comparisons of one result file."""
    return sorted(
        tuple(pair)
        for files in groups.values()
        for pair in files.get(name, ())
    )


def load_result(path, split, pairs):
    """Map the comparisons of one result file to their values."""
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["descriptive"] or result["set"]["split"] != split:
        raise ValueError(f"{path.name} isn't a result for the set {split}")
    made = [(row["a"], row["b"]) for row in result["comparisons"]]
    if sorted(made) != pairs or len(made) != len(set(made)):
        raise ValueError(f"{path.name} doesn't have the listed comparisons")
    return dict(zip(made, result["comparisons"], strict=True))


def correct(final, folder):
    groups = final["groups"]
    results = {
        name: load_result(folder / name, split, planned(groups, name))
        for name, split in final["results"].items()
    }
    for group, files in groups.items():
        tests = [
            {"result": name, **results[name][tuple(pair)]}
            for name, pairs in files.items()
            for pair in pairs
        ]
        corrected = holm([test["p"] for test in tests])
        for test, value in zip(tests, corrected, strict=True):
            yield {
                "group": group,
                **{field: test[field] for field in ("result", *FIELDS)},
                "tests": len(tests),
                "p_holm": value,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    final = tomllib.loads(FINAL.read_text(encoding="utf-8"))
    for line in correct(final, args.folder):
        print(json.dumps(line))


if __name__ == "__main__":
    main()
