"""Decide which turns count, and write them down with all that is known.

A turn has the texts of its request, the right reply, what the site offered
for each condition, and the records that it comes from. For the data card
there are the reasons of all others, the sources, and the hashes of all files.
candidates.jsonl has all turns that near.py should compare.
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

from reader.turns import blind, site, subjects, write
from reader.turns.files import (
    ADDRESS,
    digest,
    identity,
    mark,
    report,
    save,
)
from reader.turns.server import finished
from reader.turns.settings import SPLITS, TURNS, WORDINGS_FILE

USED = "used"
LEAST = 40  # training turns for each decision, or the counts say so
FOR_JUDGES = 30  # turns that count, and as many that the second model refused


def marked(path):
    """Read which turns near.py marked, for which message."""
    held = json.loads(path.read_text("utf-8")) if path.exists() else {}
    return {(name, one["message"]) for name, one in held.items()}


class Fates:
    """Say for each planned turn whether it counts, or why not."""

    def __init__(self, folder, plans):
        """Read what the steps before wrote.

        close.json has those that near.py found.

        :raises ValueError: if a file belongs to other plans or messages.
        """
        self.plans = {one["name"]: one for one in plans}
        self.written = {}
        for row in finished(folder / "written.jsonl"):
            if row["plan"] != identity(self.plans[row["name"]]):
                raise ValueError("the messages are of other plans: run write")
            self.written[row["name"]] = row
        self.differ = {}
        for row in finished(folder / "blind.jsonl"):
            name = row["name"]
            texts = self.written[name]["written"] or {"message": None}
            turn = identity(self.plans[name], texts["message"])
            if row["turn"] != turn:
                raise ValueError("the verdicts are of other turns: run blind")
            self.differ[name] = row["differ"]
        self.close = marked(folder / "close.json")

    def texts(self, name):
        return self.written[name]["written"]

    def alone(self, one):
        """Judge a turn without the others."""
        name = one["name"]
        if write.waits(one):
            return f"waits for a version with {', '.join(one['needs'])}"
        if name not in self.written:
            return "not written yet"
        if not self.texts(name):
            trouble = self.written[name]["tries"][-1]["trouble"]
            return f"no message: {trouble.partition(':')[0]}"
        if name not in self.differ:
            return "not read yet"
        if (name, mark(self.texts(name)["message"])) in self.close:
            return "too close to a private question"
        if self.differ[name]:
            return f"the second model differs in: {self.differ[name][0]}"
        if ADDRESS.search(json.dumps(self.texts(name), ensure_ascii=False)):
            return "it has the address of a person"
        return USED

    def all(self):
        """Return the fate of each plan by its name.

        Two turns with the same request must not have two answers, and the
        same turn counts once.
        """
        found = {name: self.alone(one) for name, one in self.plans.items()}
        good = [name for name, fate in found.items() if fate == USED]
        asked = {}
        for name in good:
            texts = self.texts(name)
            replies = asked.setdefault((texts["system"], texts["user"]), {})
            replies.setdefault(texts["reply"], []).append(name)
        for replies in asked.values():
            for names in replies.values():
                again = names[1:] if len(replies) == 1 else names
                for name in again:
                    found[name] = (
                        "it is there already"
                        if len(replies) == 1
                        else "the same request has another answer, too"
                    )
        return found


def row_of(one, texts, commit):
    """Return a turn for the training or the test."""
    names = (
        "name",
        "pattern",
        "group",
        "language",
        "page_language",
        "twin",
        "families",
        "records",
    )
    return {
        **{name: one[name] for name in names},
        # The turns of one conversation, or of one family of records, are no
        # independent cases: a test of significance has to move them together.
        "conversation": one["twin_of"] or one["name"],
        "family": one["families"][0],
        "subjects": subjects_of(one),
        "changes": sorted(changed(one)),
        "want": one["want"],
        "product": commit,
        **texts,
    }


def subjects_of(one):
    """Return all subjects of a turn, also those of the searches before it."""
    searches = one["want"]["search"], one["search"], *one["earlier"]
    found = {search.get("topic") for search in searches}
    return sorted(filter(None, found | {one["want"]["topic"]}))


def candidate(one, message):
    """Return the texts of a turn that near.py compares."""
    return {
        "name": one["name"],
        "message": message,
        "subjects": subjects_of(one),
    }


def changed(one):
    """Name what is different after a turn that follows another search."""
    if not one["search"] or one["want"]["kind"] in write.QUESTIONS:
        return set()
    old, new = one["search"], one["want"]["search"]
    return {name for name in old | new if old.get(name) != new.get(name)}


def decisions(turns):
    """Count the decisions that the turns of a split teach."""
    found = Counter()
    for row in turns:
        said = json.loads(row["reply"])
        kind = said["kind"]
        found[f"kind {kind}"] += 1
        found["starts over"] += kind == "new_search" and bool(row["changes"])
        found[f"changes {len(row['changes'])}"] += bool(row["changes"])
        found[f"{row['language']} on {row['page_language']}"] += 1
        found[f"twin {row['twin']}"] += bool(row["twin"])
        found.update(
            f"{one['field']} {'/'.join(one['offered'])}: {one['role']}"
            for one in row["conditions"]
        )
        found.update(f"role {one['role']}" for one in row["conditions"])
    return {name: many for name, many in found.items() if many}


def _sources(folder, turns):
    """Return the public records behind the turns, with their licences."""
    used = {name for row in turns for name in row["records"]}
    shown = {title for row in turns for title in row.pop("shown")}
    found = []
    for row in subjects.load_pool(folder / "pool.jsonl"):
        if row["id"] in used or row["title"] in shown:
            names = ("id", "source", "license", "publisher", "title")
            one = {name: row[name] or "" for name in names}
            found.append({k: ADDRESS.sub("", v) for k, v in one.items()})
    return sorted(found, key=lambda one: one["id"])


def _for_judges(folder, fates, plans, found):
    """Set turns aside that two judges read without knowing the verdict."""
    rng = random.Random(TURNS["draw"]["seed"])
    both = {
        "counts": [name for name, fate in found.items() if fate == USED],
        "refused": [
            name for name, fate in found.items() if "second model" in fate
        ],
    }
    key = {}
    for verdict, names in both.items():
        picked = rng.sample(names, min(FOR_JUDGES, len(names)))
        key |= dict.fromkeys(picked, verdict)
    names = sorted(key)
    rng.shuffle(names)
    sample = [
        {
            "name": name,
            "page": blind.page(plans[name]),
            "message": fates.texts(name)["message"],
            "intended": plans[name]["facts"],
        }
        for name in names
    ]
    save(folder / "judges.jsonl", sample)
    report(folder, "judges-key", key)


def manifest(folder, commit):
    """Write down what the turns were made with, and what came out."""
    here = Path(__file__).parent
    files = {*here.glob("*.py"), *here.glob("*.toml"), WORDINGS_FILE}
    made = [*folder.glob("*.jsonl"), *folder.glob("*.json")]
    text = {
        "product": commit,
        "python": sys.version.split()[0],
        "models": {k: TURNS[k] for k in ("writer", "second_reader")},
        "options": TURNS["options"],
        "programs, settings and prompts": {
            path.name: digest(path) for path in sorted(files)
        },
        "files": {
            path.name: digest(path)
            for path in sorted(made)
            if path.name != "manifest.json"
        },
    }
    path = folder / "manifest.json"
    path.write_text(json.dumps(text, indent=1) + "\n", encoding="utf-8")


def export(folder, plans):
    """Write the turns of each split, and all that the data card needs."""
    commit, fates = site.source(), Fates(folder, plans)
    found = fates.all()
    why, steps = {}, {}
    turns = {split: [] for split in SPLITS}
    for one in plans:
        fate = found[one["name"]]
        kind = f"{one['split']} {one['group']} {one['language']}"
        why.setdefault(kind, Counter())[fate] += 1
        for step in set(one["pattern"].partition(" > ")[2].split()):
            steps.setdefault(step, Counter())[fate] += 1
        if fate == USED:
            row = row_of(one, fates.texts(one["name"]), commit)
            turns[one["split"]].append(row | {"shown": one["shown"]})
    save(
        folder / "sources.jsonl",
        _sources(folder, [row for some in turns.values() for row in some]),
    )
    save(
        folder / "candidates.jsonl",
        [
            candidate(fates.plans[name], fates.texts(name)["message"])
            for name, fate in found.items()
            if fate == USED
        ],
    )
    for split, some in turns.items():
        save(folder / f"turns-{split}.jsonl", some)
        report(folder, f"decisions-{split}", decisions(some))
    _for_judges(folder, fates, fates.plans, found)
    report(folder, "fates", why)
    report(folder, "fates-by-step", steps)
    decided = decisions(turns["train"])
    names = ("role remove", "role exclude", "role topic", "starts over")
    few = {n: decided.get(n, 0) for n in names if decided.get(n, 0) < LEAST}
    counts = {name: len(some) for name, some in turns.items()}
    report(folder, "turns", counts | {"too few": few})
    manifest(folder, commit)
