"""Draw the blind samples, and count the verdicts by the rules of the protocol.

`sample` writes the items for two judges. `third` writes the disputed items
for the third judge, mixed with as many undisputed ones. `result` counts.
"""

import argparse
import json
import shutil
from pathlib import Path

from embedding.artifacts import jsonl, private_directory, write_jsonl
from embedding.bv5.sampling import key

SIZE = 200
JUDGES = ("claude", "codex")
RUBRICS = Path(__file__).with_name("rubrics")


def questions(rows, styles):
    """Written questions with their document and what the rubric names."""
    for row in rows:
        if row["pool"] == row["source"]:
            style = styles[row["document"]["id"]]
            shown = {"language": row["language"], "style": style}
            yield row["id"], row["query"], row["document"], shown


def negatives(rows):
    """One hard negative of each different query, drawn from all it has."""
    asked = set()
    for row in rows:
        if row["negatives"] and row["query"] not in asked:
            asked.add(row["query"])
            doc = min(
                row["negatives"], key=lambda doc: key("check", doc["id"])
            )
            yield row["id"], row["query"], doc, {}


def give(folder, items, rubric):
    folder.mkdir(mode=0o700, parents=True)
    write_jsonl(folder / "items.jsonl", items)
    shutil.copy(RUBRICS / f"{rubric}.txt", folder / "rubric.txt")


def sample(root, folder, kind, attempt):
    rows = list(jsonl(root / "ours.jsonl"))
    pools = {row["id"]: row["pool"] for row in jsonl(root / "pairs.jsonl")}
    rows = [{**row, "pool": pools[row["id"]]} for row in rows]
    if kind == "questions":
        records = jsonl(root / "candidates.jsonl")
        found = questions(
            rows,
            {f"{row['source']}/{row['id']}": row["style"] for row in records},
        )
    else:
        found = negatives(rows)
    chosen = sorted(found, key=lambda row: key(kind, attempt, row[0]))[:SIZE]
    items = [
        {
            "item": index,
            "text": query,
            "record_title": doc["title"],
            "record_text": doc["text"],
            **shown,
        }
        for index, (_, query, doc, shown) in enumerate(chosen)
    ]
    for judge in JUDGES:
        give(folder / judge, items, kind)
    write_jsonl(folder / "key.jsonl", [{"id": row[0]} for row in chosen])


def verdicts(folder, judge):
    """Return {item: bad}. An item without a verdict is bad."""
    path = folder / judge / "verdicts.jsonl"
    given = {row["item"]: row["verdict"] != "good" for row in jsonl(path)}
    items = jsonl(folder / judge / "items.jsonl")
    return {row["item"]: given.get(row["item"], True) for row in items}


def third(folder, kind):
    one, two = (verdicts(folder, judge) for judge in JUDGES)
    order = sorted(one, key=lambda item: key("third", str(item)))
    disputed = [item for item in order if one[item] != two[item]]
    others = [item for item in order if one[item] == two[item]]
    chosen = {*disputed, *others[: len(disputed)]}
    items = jsonl(folder / JUDGES[0] / "items.jsonl")
    give(
        folder / "third", [row for row in items if row["item"] in chosen], kind
    )


def kappa(one, two):
    """Cohen's kappa of two lists of yes or no."""
    size = len(one)
    seen = sum(a == b for a, b in zip(one, two, strict=True)) / size
    a, b = sum(one) / size, sum(two) / size
    chance = a * b + (1 - a) * (1 - b)
    return (seen - chance) / (1 - chance) if chance < 1 else 1.0


def result(folder):
    one, two = (verdicts(folder, judge) for judge in JUDGES)
    last = verdicts(folder, "third") if (folder / "third").exists() else {}
    bad = [one[item] if one[item] == two[item] else last[item] for item in one]
    return {
        "items": len(one),
        "bad": sum(bad),
        **{
            f"bad for {name}": sum(rows.values())
            for name, rows in zip(JUDGES, (one, two), strict=True)
        },
        "disputed": sum(one[item] != two[item] for item in one),
        "kappa": round(kappa(list(one.values()), list(two.values())), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("sample", "third", "result"))
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("kind", choices=("questions", "negatives"))
    parser.add_argument("--attempt", choices=("1", "2"), default="1")
    args = parser.parse_args()
    if args.step == "sample":
        sample(
            private_directory(args.root), args.folder, args.kind, args.attempt
        )
    elif args.step == "third":
        third(args.folder, args.kind)
    else:
        print(json.dumps(result(args.folder)))


if __name__ == "__main__":
    main()
