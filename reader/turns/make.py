"""Make the turns that the model learns from, step by step.

python -m reader.turns.make STEP FOLDER, with the steps in this order:

subjects  the first model copies subjects from public records
write     the first model writes the messages, the site's code checks them
blind     the second model reads them without the answer
rows      the turns that passed both, for training, choosing and the test

FOLDER needs the public records in pool.jsonl. Every step goes on where it
stopped. It ends with 3 if the server left out requests that another run
should ask again. With ANSWER_ADDRESS=none, a step uses the replies that the
folder already has.
"""

import argparse
import fcntl
import random
import sys
from collections import Counter
from pathlib import Path

from reader.turns import blind, export, plan, site, subjects, write
from reader.turns.files import identity, report, save
from reader.turns.server import Model, NoAnswer, finished
from reader.turns.settings import NAMES, TURNS, wordings_needed

# Some records have no subject that one can copy.
RECORDS_FOR_ONE = 1.8
ASK_AGAIN = 3


def make_subjects(folder):
    """Copy a subject from each drawn record."""
    model = Model(TURNS["writer"], folder / "asked-subjects.jsonl")
    pool = subjects.load_pool(folder / "pool.jsonl")
    records = {
        split: round(many * RECORDS_FOR_ONE)
        for split, many in plan.wanted().items()
    }
    found, why, seen = [], Counter(), set()
    todo = subjects.drawn(pool, records)
    names, first = _publishers(pool), {}
    for row in filter(subjects.usable, pool):
        first.setdefault((row["publisher"], row["language"]), row["id"])
    for number, row in enumerate(todo, 1):
        model.progress(number, len(todo))
        try:
            phrases, trouble = subjects.ask(model, row)
        except NoAnswer:
            why["no answer yet"] += 1
            continue
        same = phrases and phrases["subject"].casefold()
        if same in seen:  # It could come into two splits.
            phrases, trouble = None, "seen before"
        why[trouble or "good"] += 1
        if phrases:
            seen.add(same)
            split = subjects.split_of(row["family"])
            among = names[split, row["language"]]
            publisher = random.Random(row["id"]).choice(among)
            if row["publisher"] in among:
                publisher = row["publisher"]
            found.append(
                {
                    "record": row["id"],
                    "family": row["family"],
                    "split": split,
                    "language": row["language"],
                    "publisher": publisher,
                    # A record that names this publisher, for the credits.
                    "named_in": row["id"]
                    if publisher == row["publisher"]
                    else first[publisher, row["language"]],
                    "phrases": phrases,
                }
            )
    save(folder / "subjects.jsonl", found)
    report(folder, "subjects", why)
    return model.missed


def _publishers(pool):
    """Give each publisher that the site can read to one split."""
    fixed = {
        office: split
        for split, names in NAMES.items()
        for both in names["by"]
        for _, office in both
    }
    found = {}
    for chinese, names in subjects.publishers(pool).items():
        for name in names:
            split = fixed.get(name) or subjects.split_of(f"publisher {name}")
            language = "zh" if chinese else "en"
            found.setdefault((split, language), []).append(name)
    return found


def _plans(folder):
    """Return the plans, which the first run draws for all others."""
    path = folder / "plans.jsonl"
    if not path.exists():
        pool = [
            row | {"split": subjects.split_of(row["family"])}
            for row in subjects.load_pool(folder / "pool.jsonl")
            if subjects.usable(row)
        ]
        save(path, plan.plan(finished(folder / "subjects.jsonl"), pool))
    return finished(path)


def make_messages(folder):
    """Write a message for each plan, in several tries if need be."""
    model = Model(TURNS["writer"], folder / "asked-write.jsonl")
    found, why, messages = [], Counter(), {}
    todo = _plans(folder)
    for number, one in enumerate(todo, 1):
        model.progress(number, len(todo))
        try:
            if one["twin"] == "page":  # the same message on another page
                message = messages.get(one["twin_of"], "")
                written, trouble = write.checked(one, message)
                tries = [{"message": message, "trouble": trouble}]
                tries = [] if written else tries
            else:
                written, tries = write.write(model, one)
        except NoAnswer:
            why["no answer yet"] += 1
            continue
        if written:
            messages[one["name"]] = written["message"]
        why["written" if written else "given up"] += 1
        why.update("retry: " + t["trouble"].split(":")[0] for t in tries)
        found.append(
            {
                "name": one["name"],
                "plan": identity(one),
                "written": written,
                "tries": tries,
            }
        )
    save(folder / "written.jsonl", found)
    report(folder, "messages", why)
    return model.missed


def make_blind(folder):
    """Let the second model read each message without its answer."""
    model = Model(TURNS["second_reader"], folder / "asked-blind.jsonl")
    plans = {one["name"]: one for one in _plans(folder)}
    todo = [r for r in finished(folder / "written.jsonl") if r["written"]]
    found, why = [], Counter()
    for number, row in enumerate(todo, 1):
        model.progress(number, len(todo))
        one, message = plans[row["name"]], row["written"]["message"]
        try:
            value, other = blind.read(model, one, message)
        except NoAnswer:
            why["no answer yet"] += 1
            continue
        why.update(other or ["agree"])
        found.append(
            {
                "name": row["name"],
                "turn": identity(one, message),
                "message": message,
                "facts": one["facts"],
                "differ": other,
                "read": value,
            }
        )
    save(folder / "blind.jsonl", found)
    report(folder, "second-reader", why)
    return model.missed


def make_rows(folder):
    """Write the turns that count, and why the others don't."""
    export.export(folder, _plans(folder))
    return 0


STEPS = {
    "subjects": make_subjects,
    "write": make_messages,
    "blind": make_blind,
    "rows": make_rows,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("folder", type=Path)
    options = parser.parse_args()
    wordings_needed()
    site.source()
    with (options.folder / ".lock").open("w") as lock:
        # Two runs would ask everything twice.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        missed = STEPS[options.step](options.folder)
    if missed:
        print(f"{missed} requests have no answer yet", file=sys.stderr)
        sys.exit(ASK_AGAIN)


if __name__ == "__main__":
    main()
