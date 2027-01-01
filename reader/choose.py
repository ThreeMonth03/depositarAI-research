"""Choose the run that goes on, by the scores on the choosing turns.

python -m reader.choose FOLDER RUN RUN [RUN] reads what `reader.turns.score`
wrote: score-untouched.json for the model without training, and for each run
score-RUN.json for the final file and score-RUN-before.json for the trained
model before the way back. With two runs, the better one goes on. Of three
seeds the middle one does, if it keeps the three rules of Issue #52.

"Better" means more right turns, then fewer conditions wrongly added, then
the smaller seed, which is the last part of a name. We added the second and
the third part when two runs had the same number of right turns.
"""

import argparse
import json
from pathlib import Path

from reader.turns.compare import compared

MOST_LOST = 4  # right turns, on the way back
LEAST_GAIN = 3  # turns repaired, less those broken
SEEDS = 3


def total(found, name):
    return sum(row[name] for row in found.values())


def summary(before, after, untouched):
    """Return the numbers of one run that the rules are about."""
    return {
        "right": total(after, "right"),
        "before the way back": total(before, "right"),
        "added": total(after, "added"),
        "lost": total(after, "lost"),
        **compared(after, untouched),
    }


def ranked(runs):
    """Return the names of the runs, the best one first."""

    def place(name):
        seed = int(name.rpartition("-")[2])
        return -runs[name]["right"], runs[name]["added"], seed

    return sorted(runs, key=place)


def rules(run, untouched):
    """Say which rules of the Issue a run keeps."""
    gain = run["repaired"] - run["broken"]
    return {
        f"at most {MOST_LOST} fewer right after the way back": run[
            "before the way back"
        ]
        - run["right"]
        <= MOST_LOST,
        f"repairs at least {LEAST_GAIN} more than it breaks": gain
        >= LEAST_GAIN,
        "adds no more conditions wrongly than without training": run["added"]
        <= total(untouched, "added"),
    }


def choose(runs, untouched):
    """Return the run that goes on, and the rules that it keeps."""
    order = ranked(runs)
    if len(order) != SEEDS:
        return {"goes on": order[0], "rules": {}}
    middle = order[1]
    kept = rules(runs[middle], untouched)
    goes_on = middle if all(kept.values()) else None
    return {"middle": middle, "goes on": goes_on, "rules": kept}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    if len({*args.runs}) < len(args.runs):
        parser.error("each run counts once")

    def score(name):
        return json.loads((args.folder / f"score-{name}.json").read_text())

    untouched = score("untouched")
    runs = {
        name: summary(score(f"{name}-before"), score(name), untouched)
        for name in args.runs
    }
    print(json.dumps({"runs": runs, **choose(runs, untouched)}, indent=1))


if __name__ == "__main__":
    main()
