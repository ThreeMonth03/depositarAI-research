"""Give finished turns the request of a later version of the site.

python -m reader.turns.again FOLDER NEW reads the turns of FOLDER and writes
them to NEW, with the texts and the right reply of the version that turns.toml
names as `again`. Messages, splits and twins stay the same. No model takes
part: the plan of a turn also settles the fields that are new. A turn that
this version doesn't read as planned is left out, and the reason is counted.

With --waiting, the turns come in that waited for this version, if they passed
the second reader. Those for the training stand in turns-train.jsonl. Those for
choosing and for the test get files of their own, so that the old turns stay a
fair comparison. near.py reads candidates.jsonl, and what it finds belongs into
FOLDER/close-waiting.json.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from reader.turns import export, site, write
from reader.turns.files import mark, report, save
from reader.turns.server import rows
from reader.turns.settings import SPLITS, TURNS, wordings_needed

MOST_LOST = 0.05  # of a split. With more, it would be another test.


def again(plans, turns):
    """Return the turns that this version still reads, and why not others."""
    kept, why, answers = [], Counter(), {}
    for row in turns:
        texts, trouble = write.checked(plans[row["name"]], row["message"])
        if not texts:
            why[str(trouble).partition(":")[0]] += 1
            continue
        kept.append(row | texts | {"product": TURNS["product"]["commit"]})
        asked = answers.setdefault((texts["system"], texts["user"]), set())
        asked.add(texts["reply"])
    if any(len(replies) > 1 for replies in answers.values()):
        raise ValueError("one request has two answers")
    return kept, why


def lesson(turns):
    """Count the answers about the filters in force."""
    found = Counter()
    for row in turns:
        said = json.loads(row["reply"]).get("limits")
        if said is None:
            continue
        kind = json.loads(row["reply"])["kind"]
        found["turns"] += 1
        found["turns with remove"] += "remove" in said.values()
        found.update(f"{kind}: {one}" for one in said.values())
        found.update(f"{name}: {one}" for name, one in said.items())
    return found


def waiting(folder, plans):
    """Return the finished turns that no version before could read."""
    fates = export.Fates(folder, plans.values())
    close = export.marked(folder / "close-waiting.json")
    found = {split: [] for split in SPLITS}
    for name, one in plans.items():
        if not one["needs"] or fates.alone(one) != export.USED:
            continue
        texts = {"message": fates.texts(name)["message"]}
        if (name, mark(texts["message"])) not in close:
            found[one["split"]].append(export.row_of(one, texts, ""))
    return found


def read_split(folder, split, plans, more):
    """Return the turns of a split and of those that waited, with the losses.

    :param more: the turns that waited, or nothing.
    """
    turns = rows(folder / f"turns-{split}.jsonl")
    found = {split: again(plans, turns)}
    if len(turns) - len(found[split][0]) > MOST_LOST * len(turns):
        print(f"too many turns of {split} are lost", file=sys.stderr)
    if more:
        found[f"{split}-waiting"] = again(plans, more[split])
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--waiting", action="store_true")
    options = parser.parse_args()
    wordings_needed()
    all_plans = rows(options.folder / "plans.jsonl")
    plans = {one["name"]: one for one in all_plans}
    more = waiting(options.folder, plans) if options.waiting else {}
    product = TURNS["product"]
    product["commit"] = product["again"]
    site.source()
    options.new.mkdir()
    save(options.new / "plans.jsonl", all_plans)
    many, lost, limits = {}, {}, {}
    for split in SPLITS:
        found = read_split(options.folder, split, plans, more)
        for name, (some, reasons) in found.items():
            many[name], lost[name] = len(some), reasons
        files = {name: some for name, (some, _) in found.items()}
        if split == "train" and more:
            files = {split: [turn for some in files.values() for turn in some]}
        for name, some in files.items():
            save(options.new / f"turns-{name}.jsonl", some)
            report(options.new, f"decisions-{name}", export.decisions(some))
            limits[name] = lesson(some)
    if more:
        some = [
            export.candidate(plans[row["name"]], row["message"])
            for rows_of_split in more.values()
            for row in rows_of_split
        ]
        save(options.new / "candidates.jsonl", some)
    report(options.new, "again", {"left": many, "lost": lost})
    report(options.new, "limits", limits)
    export.manifest(options.new, product["commit"])


if __name__ == "__main__":
    main()
