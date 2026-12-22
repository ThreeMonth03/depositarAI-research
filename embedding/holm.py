"""Correct the p-values of all comparisons with Holm's method.

final.toml names the groups, and for each group the result files and their
comparisons. This program reads all these files from one folder. It stops if
a file is missing, or if its comparisons aren't the listed ones.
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


def load_result(folder, name, groups):
    """Map the comparisons of one result file to their values."""
    result = json.loads((folder / name).read_text(encoding="utf-8"))
    if result["descriptive"]:
        raise ValueError(f"{name} is descriptive and can't be tested")
    made = {(row["a"], row["b"]): row for row in result["comparisons"]}
    if sorted(made) != planned(groups, name):
        raise ValueError(f"{name} doesn't have the listed comparisons")
    return made


def correct(groups, folder):
    names = {name for files in groups.values() for name in files}
    results = {name: load_result(folder, name, groups) for name in names}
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
    groups = tomllib.loads(FINAL.read_text(encoding="utf-8"))["groups"]
    for line in correct(groups, args.folder):
        print(json.dumps(line))


if __name__ == "__main__":
    main()
