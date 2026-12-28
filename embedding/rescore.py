"""Score the stages of the search again from their saved vectors.

    check LAB OUTPUT

scores each stage and the projection with the grades that they used. Every
value must come out as before, apart from the hash of the scoring code. So the
program shows whether this checkout and this machine still give the numbers
that chose the recipe. It prints a line for each score, with every value that
differs, and ends with status 1 if there is one. LAB, the folder of
embedding.search, stays as it is.

    final LAB JOB.toml

scores stages 1 to 3 with the grades of today, as section 7 of docs/PROTOCOL.md
asks. JOB.toml is the file for embedding.report. Its table [validation] names
the grades. The program writes stage-N-final.json next to stage-N.json for the
report, and changes no older file.

Both rank the catalog again. Use the number of threads that the search had.
"""

import argparse
import json
import os
import sys
import tomllib
from pathlib import Path

from embedding import score
from embedding.artifacts import private_directory
from embedding.inputs import read_json
from embedding.search import toml_table

STAGES = ("stage-1", "stage-2", "stage-3")
GRADES = ("qrels", "undecidable")


def saved_grades(lab, name):
    """Find the copies of the grades that the search keeps for a score."""
    return {
        key: str(path)
        for key in GRADES
        for path in lab.glob(f"{name}.{key}*")
        if path.name in {f"{name}.{key}", f"{name}.{key}.gz"}
    }


def score_again(lab, name, grades, output):
    """Score the models of a stage, and return the scorer's exit code."""
    text = (lab / f"{name}.toml").read_text(encoding="utf-8")
    config = tomllib.loads(text)
    tables = [("[set]", {**config["set"], **grades})]
    tables += [("[[arm]]", arm) for arm in config["arm"]]
    plan = output.with_suffix(".toml")
    text = "\n".join(toml_table(*table) for table in tables)
    plan.write_text(text, encoding="utf-8")
    rankings = output.with_suffix(".rankings.jsonl")
    options = [plan, output, "--rankings", rankings]
    return score.main(list(map(str, options)))


def values(result, place=()):
    """Map the place of each single value in a result to the value."""
    if not isinstance(result, dict | list) or not result:
        return {".".join(place): result}
    items = result if isinstance(result, dict) else dict(enumerate(result))
    return {
        name: value
        for key, item in items.items()
        for name, value in values(item, (*place, str(key))).items()
    }


def compare(name, old, new):
    """Report both scorers, the number of values and all that differ."""
    scorers = [result.pop("scorer_sha256") for result in (old, new)]
    old, new = values(old), values(new)
    places = sorted(old.keys() | new.keys())
    # A null value isn't a missing value.
    pairs = {p: [x.get(p, "absent") for x in (old, new)] for p in places}
    return {
        "score": name,
        "scorers": scorers,
        "values": len(places),
        "different": {
            k: pair for k, pair in pairs.items() if pair[0] != pair[1]
        },
    }


def check(lab, folder):
    names = [path.stem for path in lab.glob("stage-[1-5].json")]
    names += [path.stem for path in lab.glob("projection-*.json")]
    if not names:
        raise SystemExit("this folder has no score of the search")
    private_directory(folder)
    different = False
    for name in sorted(names):
        output = folder / f"{name}.json"
        if code := score_again(lab, name, saved_grades(lab, name), output):
            return code
        old = read_json(lab / output.name)
        line = compare(name, old, read_json(output))
        print(json.dumps(line), flush=True)
        different = different or bool(line["different"])
    return int(different)


def final(lab, job):
    config = tomllib.loads(job.read_text(encoding="utf-8"))["validation"]
    folder = job.absolute().parent
    grades = {k: str(folder / config[k]) for k in GRADES if k in config}
    for name in STAGES:
        output = lab / f"{name}-final.json"
        if code := score_again(lab, name, grades, output):
            return code
        old, new = read_json(lab / f"{name}.json"), read_json(output)
        if old["rankings_sha256"] != new["rankings_sha256"]:
            print(f"{name} has other rankings than before", file=sys.stderr)
            return 1
    return 0


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, file in (("check", "output"), ("final", "job")):
        command = commands.add_parser(name)
        command.add_argument("lab", type=Path)
        command.add_argument(file, type=Path)
    args = parser.parse_args(argv)
    if args.command == "check":
        return check(args.lab, args.output)
    return final(args.lab, args.job)


if __name__ == "__main__":
    raise SystemExit(main())
