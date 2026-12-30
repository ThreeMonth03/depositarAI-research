"""Let the teacher write a search text for one record after another.

The method follows InPars (https://arxiv.org/abs/2202.05144) and Promptagator
(https://arxiv.org/abs/2209.11755). The teacher never sees the title, the
publisher or an identifier of the record. Rules and a second question to the
teacher then refuse bad texts. Stop the program at any time. The same command
goes on with the next record.
"""

import argparse
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from search.catalog.errors import UnsafeQuery
from search.catalog.query import normalize_query

from embedding.artifacts import jsonl, private_directory, sha256, write_jsonl
from embedding.bm25 import tokens
from embedding.bv5 import questions
from embedding.bv5.documents import personal
from embedding.bv5.sampling import key, pick
from embedding.catalog import grams, normalized, similar
from reranker.lists import teacher
from reranker.lists.search import words
from reranker.lists.settings import (
    OTHER,
    QUERIES,
    SPLITS,
    STYLES,
    TEACHER,
    prompt,
)

FRAME = frozenset(
    "i want search query find look know about data dataset information "
    "我想 想查 查詢 想找 找尋 尋找 想了 了解 想要 要查 相關 關資 資料 "
    "資訊".split()
)
LANGUAGES = {"zh": "Traditional Chinese", "en": "English"}
ADDRESS = re.compile(
    r"https?://\S+|www\.\S+|\b(?:doi\s*:?\s*)?10\.\d{4,9}/\S+", re.I
)
TEXT = {"type": "string"}
WRITE = {
    "conditions": {
        "type": "array",
        "maxItems": 3,
        "items": teacher.closed({"evidence": TEXT, "words": TEXT}),
    },
    "query": TEXT,
    "translation": TEXT,
}
CHECKS = ("supported", "same", "natural")
CHECK = {name: {"type": "boolean"} for name in CHECKS}


def hide(name, text):
    """Take a name out of a text, whatever signs stand between its letters."""
    letters = normalized(name)
    if len(letters) < 4:
        return text
    pattern = r"[\W_]*".join(map(re.escape, letters))
    return re.sub(pattern, " ", text, flags=re.I)


def shown(record):
    """Return what the teacher may know of a record, in the product's words."""
    notes = ADDRESS.sub(" ", unicodedata.normalize("NFKC", record["notes"]))
    for name in (record["title"], record["organization"]):
        notes = hide(name, notes)
    return {
        "description": " ".join(notes.split())[: QUERIES["notes"]],
        "keywords": record["tags"],
        "columns": record["columns"],
        "formats": record["formats"],
    }


def draw(record):
    """Draw the style of a record's query, the same on every machine."""
    styles = [
        name for name, share in QUERIES["styles"].items() for _ in range(share)
    ]
    return pick(styles, QUERIES["seed"], record["id"])


def written(record, style):
    language = record["language"]
    system = prompt("write").format(
        language=LANGUAGES[language],
        other=LANGUAGES[OTHER[language]],
        style=STYLES[style],
    )
    limit = TEACHER["query_tokens"]
    return teacher.request(system, shown(record), WRITE, limit)


def checked(record, reply):
    payload = {
        "description": shown(record),
        "query": reply["query"],
        "translation": reply["translation"],
    }
    limit = TEACHER["check_tokens"]
    return teacher.request(prompt("check"), payload, CHECK, limit)


def new_number(text, given):
    """Find a number that the record doesn't have, also not as a ROC year."""
    known = {int(number) for number in re.findall(r"\d+", given)}
    known |= {n + 1911 for n in known if n < 200}
    known |= {n - 1911 for n in known if 1911 < n < 2111}
    text = unicodedata.normalize("NFKC", text)
    return any(int(n) not in known for n in re.findall(r"\d+", text))


def copied(title, text):
    """Tell if a text is part of a title, or takes most words from it."""
    words = set(tokens(text))
    return normalized(text) in normalized(title) or (
        len(words & set(tokens(title))) > QUERIES["copied"] * len(words)
    )


def bad_text(record, text, language, style):
    """Name the first rule that one form of a query breaks."""
    if not text.strip() or "\n" in text:
        return "no single line"
    try:
        normalize_query(text)
    except UnsafeQuery:
        return "not accepted by the product"
    if personal(text):
        return "personal data"
    if questions.foreign_characters(
        text, language
    ) or questions.wrong_language(text, language, style):
        return "wrong language"
    if questions.RECORD.search(text):
        return "talks about the record"
    if copied(record["title"], text):
        return "copies the title"
    if new_number(text, json.dumps(shown(record), ensure_ascii=False)):
        return "number not in the record"
    return None


def refusal(record, reply, style):
    """Name the first rule that a reply breaks, or return nothing."""
    if reply is None:
        return "unreadable reply"
    conditions, language = reply["conditions"], record["language"]
    if not conditions and not reply["query"].strip():
        return "skipped by the teacher"
    if not conditions or (style == "question" and len(conditions) != 2):
        return "wrong number of conditions"
    given = normalized(" ".join(map(str, shown(record).values())))
    if any(
        len(normalized(item["evidence"])) < 2
        or normalized(item["evidence"]) not in given
        for item in conditions
    ):
        return "evidence not in the record"
    return bad_text(record, reply["query"], language, style) or bad_text(
        record, reply["translation"], OTHER[language], style
    )


def alike(record):
    """Name what a record shares with its series: the title or the notes."""
    return {record["family"], normalized(record["notes"])}


class Accepted:
    """Keep the good queries, and decide which record may come next."""

    def __init__(self):
        self.rows, self.refused = [], []
        self.sources, self.publishers = Counter(), Counter()
        self.families, self.seen = set(), {"zh": [], "en": []}

    def wants(self, record):
        owner = record["source"], record["publisher"]
        limit = QUERIES["publisher"][record["source"]]
        return (
            self.families.isdisjoint(alike(record))
            and self.publishers[owner] < limit
        )

    def full(self, source):
        return self.sources[source] == QUERIES["accepted"][source]

    def add(self, record, draft):
        self.families |= alike(record)
        language, reply = record["language"], draft["reply"]
        reason = refusal(record, reply, draft["style"])
        if reason is None:
            failed = [
                name
                for name in CHECKS
                if (draft["check"] or {}).get(name) is not True
            ]
            reason = f"check failed: {failed[0]}" if failed else None
        forms = {}
        if reason is None:
            forms = {
                language: reply["query"].strip(),
                OTHER[language]: reply["translation"].strip(),
            }
            found = {k: grams(normalized(text)) for k, text in forms.items()}
            if any(
                similar(own, other, QUERIES["near"])
                for form, own in found.items()
                for other in self.seen[form]
            ):
                reason = "asks for the same as another"
        if reason:
            self.refused.append({**draft, "reason": reason})
            return
        for form, own in found.items():
            self.seen[form].append(own)
        self.rows.append(
            {
                "id": record["id"],
                "source": record["source"],
                "publisher": record["publisher"],
                "family": record["family"],
                "language": language,
                "style": draft["style"],
                **forms,
            }
        )
        self.sources[record["source"]] += 1
        self.publishers[record["source"], record["publisher"]] += 1


def divide(rows):
    """Give whole publishers to a part, before anybody has searched.

    So the test shows what a model does with publishers that it doesn't know.
    Each source first gets its share of a part. Then others fill the rest.
    """
    owned = defaultdict(list)
    for row in rows:
        owned[row["language"], row["source"], row["publisher"]].append(row)
    order = sorted(owned, key=lambda owner: key("part", *owner))
    parts = dict.fromkeys(order, "train")
    for name, language in product(("test", "choose"), OTHER):
        sources = Counter(
            row["source"] for row in rows if row["language"] == language
        )
        total = sources.total()
        room = min(SPLITS["lists"], total // SPLITS["every"])
        share = {
            source: room * count // total for source, count in sources.items()
        }
        for shared, owner in product((True, False), order):
            size, source = len(owned[owner]), owner[1]
            if (
                owner[0] == language
                and parts[owner] == "train"
                and size <= SPLITS["publisher"][source]
                and size <= (min(room, share[source]) if shared else room)
            ):
                parts[owner] = name
                room -= size
                share[source] -= size
    return [
        {
            **row,
            "split": parts[row["language"], row["source"], row["publisher"]],
        }
        for row in rows
    ]


def subject(text):
    """Return the words of a query in no order, without "I want to find"."""
    return frozenset(words(text)) - FRAME


def repeats(rows):
    """Return the queries with the subject of one in a part before theirs.

    Every query has both languages, so this compares across them, too. It
    can't see the same subject in other words, or a part of a subject.
    """
    order = {"test": 0, "choose": 1, "train": 2}
    known = [
        (order[row["split"]], subject(row["zh"]), subject(row["en"]))
        for row in rows
    ]
    return {
        row["id"]
        for row, (part, *mine) in zip(rows, known, strict=True)
        if any(
            before < part
            and any(
                len(a & b) >= SPLITS["alike"] * len(a | b) > 0
                for a, b in zip(mine, theirs, strict=True)
            )
            for before, *theirs in known
        )
    }


def in_turn(records, accepted):
    """Yield the next record of each source until all have enough queries."""
    queues = {source: [] for source in QUERIES["accepted"]}
    for record in records:
        if record["usable"]:
            queues[record["source"]].append(record)
    waiting = {source: iter(queue) for source, queue in queues.items()}
    while waiting:
        for source in QUERIES["turns"]:
            if source not in waiting:
                continue
            record = None
            if not accepted.full(source):
                record = next(filter(accepted.wants, waiting[source]), None)
            if record is None:
                del waiting[source]
            else:
                yield record


def draft(client, record):
    """Ask for a query, and ask again if it passes all the rules."""
    style = draw(record)
    body = written(record, style)
    reply, seconds = client.ask(body)
    row = {
        "id": record["id"],
        "style": style,
        "request": body.digest,
        "reply": reply,
        "check": None,
        "seconds": seconds,
    }
    if refusal(record, reply, style) is None:
        row["check"], more = client.ask(checked(record, reply))
        row["seconds"] += more
    return row


def write(client, records, path, limit):
    """Add drafts to the file until enough of them are good."""
    done = {row["id"]: row for row in teacher.saved(path)}
    accepted = Accepted()
    total = limit or sum(QUERIES["accepted"].values())
    with teacher.log(path, lambda: (len(accepted.rows), total)) as log:
        for record in in_turn(records, accepted):
            row = done.get(record["id"])
            if row is None:
                row = draft(client, record)
                log(row)
            elif row["request"] != written(record, row["style"]).digest:
                raise ValueError("the drafts belong to other settings")
            accepted.add(record, row)
            if len(accepted.rows) == total:
                break
    return accepted


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="the folder of pool.jsonl")
    parser.add_argument("--limit", type=int, help="number of good queries")
    parser.add_argument(
        "--dry", action="store_true", help="check all requests, ask nothing"
    )
    args = parser.parse_args()
    folder = private_directory(args.folder)
    records = jsonl(folder / "pool.jsonl")
    if args.dry:
        sizes = [
            len(written(record, draw(record)).body)
            for record in records
            if record["usable"]
        ]
        print(json.dumps({"requests": len(sizes), "most bytes": max(sizes)}))
        return
    path = folder / "drafts.jsonl"
    accepted = write(teacher.Teacher(), records, path, args.limit)
    rows = divide(accepted.rows)
    twice = repeats(rows)
    rows = [row for row in rows if row["id"] not in twice]
    write_jsonl(folder / "queries.jsonl", rows)
    write_jsonl(folder / "refused.jsonl", accepted.refused)
    counts = Counter(row["reason"] for row in accepted.refused)
    parts = Counter((row["source"], row["split"]) for row in rows)
    print(
        json.dumps(
            {
                "accepted": len(accepted.rows),
                "with the subject of a query kept from training": len(twice),
                "parts": {
                    "/".join(name): count
                    for name, count in sorted(parts.items())
                },
                "refused": dict(counts.most_common()),
                "queries_sha256": sha256(folder / "queries.jsonl"),
            },
            ensure_ascii=False,
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
