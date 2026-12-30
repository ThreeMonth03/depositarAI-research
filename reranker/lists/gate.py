"""Decide by the rules in lists.toml if the grades can teach anything.

`check` reads the grades and the scores of the untrained reranker. `draw`
writes two blind packets with pairs that both put in another order. `count`
reads the verdicts. Training needs a pass of `check` and of `count`.
"""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from embedding.bv5.sampling import key
from reranker.lists.grade import read_grades, read_lists
from reranker.lists.loss import ndcg, swaps
from reranker.lists.rank import digest
from reranker.lists.settings import GATE, prompt
from reranker.settings import MODEL

JUDGES = ("claude", "codex")
VERDICTS = {"a", "b", "same", "unsure"}


def read_scores(lists, path, model=MODEL["files"]["model.safetensors"]):
    """Return the scores of each list, if nothing says another model.

    `model` is the untrained one. None takes the scores of any single model.
    """
    rows = list(jsonl(path))
    if len({row["model"] for row in rows} | ({model} - {None})) != 1:
        raise ValueError("the scores belong to another model")
    scores = {row.get("pairs"): row["scores"] for row in rows}
    try:
        found = [scores[digest(row)] for row in lists]
    except KeyError:
        raise ValueError(
            "the scores belong to other lists or another version"
        ) from None
    for row, values in zip(lists, found, strict=True):
        if len(values) != len(row["candidates"]) or not all(
            map(math.isfinite, values)
        ):
            raise ValueError("each record needs one finite score")
    return found


def reversals(grades, scores):
    """Return the pairs that the grades turn around, seen in the first ten.

    Two equal scores say nothing, so the grades can't turn them around.
    """
    better, worse, weight = swaps(grades, scores)
    scores = np.asarray(scores)
    turned = (scores[better] < scores[worse]) & (weight > 0)
    return list(zip(better[turned], worse[turned], strict=True))


def losses(grades, scores):
    """Return the plain and the weighted ordering loss of one list."""
    better, worse, weight = swaps(grades, scores)
    if not len(better):
        return 0.0, 0.0
    scores = np.asarray(scores)
    each = np.logaddexp(0, scores[worse] - scores[better])
    weighted = np.sum(each * weight) / total if (total := sum(weight)) else 0
    return float(np.mean(each)), float(weighted)


def unchanged(folder, name):
    """Return what a step wrote, if the files that it has seen are the same."""
    result = json.loads(private_file(folder / name).read_text())
    for file, known in result["files"].items():
        if sha256(folder / file) != known:
            raise ValueError(f"{file} changed since {name}")
    return result


def receipt(folder, name):
    """Accept a part of the gate only for the files that it has seen."""
    if not unchanged(folder, name)["passed"]:
        raise ValueError("the stop rules say no")


def digests(folder, *files):
    return {"files": {file: sha256(folder / file) for file in files}}


def of_judges(*names):
    """Name the files of both judges."""
    return ["/".join(("judges", x, name)) for x in JUDGES for name in names]


def check(lists, grades, scores):
    whole = list(zip(lists, grades, scores, strict=True))
    rows = [
        (row["language"], *pair)
        for row, *pair in whole
        if row["split"] == "train"
    ]
    choosing = Counter(
        row["language"]
        for row, *pair in whole
        if row["split"] == "choose" and len(swaps(*pair)[0])
    )
    if not rows:
        raise ValueError("no training lists")
    given = sum(grades, [])
    found = [losses(*pair) for _, *pair in rows]
    turned = Counter(language for language, *pair in rows if reversals(*pair))
    quality = [
        value for _, *pair in rows if (value := ndcg(*pair)) is not None
    ]
    missing = given.count(None) / len(given)
    plain, weighted = (mean(kind) for kind in zip(*found, strict=True))
    return {
        "training lists": len(rows),
        "lists with one grade only": sum(
            not len(swaps(*pair)[0]) for _, *pair in rows
        ),
        "share without a grade": missing,
        "ordering loss": plain,
        "weighted ordering loss": weighted,
        "lists with another first ten": dict(turned),
        "nDCG@10 of the untrained reranker by these grades": mean(quality)
        if quality
        else None,
        "lists for choosing with different grades": dict(choosing),
        "passed": missing <= GATE["unreadable"]
        and min(plain, weighted) >= GATE["ordering_loss"]
        and all(
            turned[x] >= GATE["changed_lists"] and choosing[x]
            for x in ("zh", "en")
        ),
    }


def sample(lists, grades, scores):
    """Draw one reversal of each list, half of them for each language."""
    chosen = []
    for language in ("zh", "en"):
        found = []
        for row, *pair in zip(lists, grades, scores, strict=True):
            turned = reversals(*pair)
            if (
                row["split"] == "train"
                and row["language"] == language
                and turned
            ):
                one = min(
                    turned,
                    key=lambda two: key("reversal", row["id"], str(two)),
                )
                found.append((row, *one))
        found.sort(key=lambda item: key("judged", item[0]["id"]))
        chosen += found[: GATE["judged"] // 2]
    return sorted(chosen, key=lambda item: key("order", item[0]["id"]))


def packets(folder, chosen, checked):
    """Hide which of two records the teacher prefers, and where they stood.

    Each item has the name of its draw. So no verdict fits another draw.
    """
    places = [(row["id"], *map(int, pair)) for row, *pair in chosen]
    texts = json.dumps([checked, places])
    draw = hashlib.sha256(texts.encode()).hexdigest()[:8]
    items, answers = [], []
    for number, (row, better, worse) in enumerate(chosen):
        first = key("side", row["id"])[0] % 2
        pair = (worse, better) if first else (better, worse)
        shown = [row["candidates"][place] for place in pair]
        topics = dict.fromkeys(candidate["topic"] for candidate in shown)
        item = f"{draw}-{number}"
        items.append(
            {
                "item": item,
                "topic": " / ".join(topics),
                "a": shown[0]["passage"],
                "b": shown[1]["passage"],
            }
        )
        answers.append({"item": item, "teacher": "b" if first else "a"})
    for judge in JUDGES:
        place = folder / judge
        place.mkdir(mode=0o700)
        write_jsonl(place / "items.jsonl", items)
        (place / "rubric.txt").write_text(prompt("judge") + "\n")
    write_jsonl(folder / "answers.jsonl", answers)


def verdicts(path):
    """Read what a judge wrote. A judge is a model and can slip."""
    rows = list(jsonl(path))
    found = {row["item"]: row["verdict"] for row in rows}
    if len(found) != len(rows) or not VERDICTS.issuperset(found.values()):
        raise ValueError("a verdict is repeated or unknown")
    return found


def chance(wins, decided):
    """Return how often fair coins would agree with the teacher so often."""
    ways = sum(math.comb(decided, n) for n in range(wins, decided + 1))
    return ways / 2**decided


def count(folder):
    """Count the pairs where both judges prefer the same record."""
    answers = {
        row["item"]: row["teacher"] for row in jsonl(folder / "answers.jsonl")
    }
    one, two = (
        verdicts(folder / judge / "verdicts.jsonl") for judge in JUDGES
    )
    if one.keys() != answers.keys() or two.keys() != answers.keys():
        raise ValueError("a judge hasn't finished, or had another draw")
    decided = [
        item for item in answers if one[item] == two[item] in ("a", "b")
    ]
    wins = sum(one[item] == answers[item] for item in decided)
    return {
        "pairs": len(answers),
        "same verdict": sum(one[item] == two[item] for item in answers),
        "decided": len(decided),
        "teacher wins": wins,
        "by chance": chance(wins, len(decided)),
        "passed": len(answers) == GATE["judged"]
        and len(decided) >= GATE["decided"]
        and wins >= GATE["teacher_wins"] * len(decided)
        and chance(wins, len(decided)) <= GATE["chance"],
    }


def report(path, result):
    text = json.dumps(result, indent=1)
    path.write_text(text + "\n")
    print(text)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("check", "draw", "count"))
    parser.add_argument("folder", type=Path, help="the folder of lists.jsonl")
    args = parser.parse_args()
    folder = private_directory(args.folder)
    if args.step == "count":
        drawn = unchanged(folder, "judges/drawn.json")["files"]
        given = of_judges("verdicts.jsonl")
        files = digests(folder, *drawn, "judges/drawn.json", *given)
        report(folder / "judged.json", count(folder / "judges") | files)
        return
    lists = read_lists(folder)
    grades = read_grades(lists, folder / "grades.jsonl")
    scores = read_scores(lists, folder / "scores.jsonl")
    if args.step == "check":
        files = [
            f"{name}.jsonl"
            for name in ("lists", "cleared", "grades", "scores")
        ]
        result = check(lists, grades, scores) | digests(folder, *files)
        report(folder / "check.json", result)
    else:
        receipt(folder, "check.json")
        chosen = sample(lists, grades, scores)
        (folder / "judges").mkdir(mode=0o700)
        packets(folder / "judges", chosen, sha256(folder / "check.json"))
        given = of_judges("items.jsonl", "rubric.txt")
        files = digests(folder, "check.json", "judges/answers.jsonl", *given)
        drawn = folder / "judges" / "drawn.json"
        drawn.write_text(json.dumps(files) + "\n")
        print(json.dumps({"pairs": len(chosen)}))


if __name__ == "__main__":
    main()
