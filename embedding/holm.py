"""Correct the p-values of all comparisons with Holm's method.

final.toml names all result files of the report with their question set, and
the comparisons of each group. This program reads the files from one folder.
It stops if a file is missing, belongs to another final.toml, or has another
set, other grades or other comparisons.
"""

import argparse
import json
import tomllib
from pathlib import Path

from embedding.artifacts import sha256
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


def load_result(final, path):
    """Read one result file after a check of all that final.toml says of it.

    A result has the hash of final.toml. The scores of the search are older,
    so there final.toml has their hash.
    """
    name = path.name
    split, older = final["results"][name], final["search"].get(name)
    result = json.loads(path.read_text(encoding="utf-8"))
    known = older or sha256(FINAL)
    if (sha256(path) if older else result["final_sha256"]) != known:
        raise ValueError(f"{name} belongs to another final.toml")
    if result["descriptive"] or result["set"]["split"] != split:
        raise ValueError(f"{name} isn't a result for the set {split}")
    made = [(row["a"], row["b"]) for row in result["comparisons"]]
    if sorted(made) != planned(final["groups"], name) or len(made) != len(
        set(made)
    ):
        raise ValueError(f"{name} doesn't have the listed comparisons")
    return result


def load_results(final, folder, without=()):
    """Map each result file to its comparisons and their values."""
    results, files = {}, {}
    for name in [name for name in final["results"] if name not in without]:
        result = load_result(final, folder / name)
        used = result["set"]["sha256"]
        if files.setdefault(result["set"]["split"], used) != used:
            raise ValueError(f"{name} has other grades than the same set had")
        results[name] = {
            (row["a"], row["b"]): row for row in result["comparisons"]
        }
    return results


def correct(final, folder):
    results = load_results(final, folder)
    for group, files in final["groups"].items():
        tests = [
            {"result": name, **results[name][tuple(pair)]}
            for name, pairs in files.items()
            for pair in pairs
        ]
        # Without a question to compare, there is no p-value. It counts as 1.
        corrected = holm([1 if t["p"] is None else t["p"] for t in tests])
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
