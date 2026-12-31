"""Pick public records, and have a model copy a subject from each of them.

The subject has to stand word for word in the record. The model also names a
part of the subject and a linked subject, which only some patterns use.
"""

import hashlib
import json
import random
import re

from reader.turns import site
from reader.turns.settings import SPLITS, TURNS
from reader.turns.shown import same_text

HAN = re.compile(r"[\u4e00-\u9fff]")
SOURCES = {"taiwan": True, "datacite": False, "datagov": False}
SYSTEM = """\
You read the record of a public dataset. Copy one phrase from it that says
what the data is about, as a person would type it into a search engine who
has never seen this record. The phrase is a noun phrase, stands in the record
word for word, and says what is described or measured: a few words, up to 12
Chinese characters or 6 English words. It has no place, year, file format,
publisher, project name or code, and no word for data in general, such as
data, dataset, list, 資料, 資料集 or 清單.

part: one side of that subject to look closer at, in 1 to 3 words that the
subject does not have: a kind of it, a group of people, a season, a material
or something that one measures about it. Name it, as the examples do.
linked: another subject from the same field that the same person could ask
about next, as short as the first one, without a common word.

Write part and linked in the language of the subject: Traditional Chinese or
English. If the record has no such phrase, write an empty text.

{"subject":"school lunch waste","part":"vegetables","linked":"pupils' weight"}
{"subject":"路燈故障通報","part":"修復時間","linked":"人行道破損"}
"""
TEXT = {"type": "string", "maxLength": 80}
FIELDS = {"subject": TEXT, "part": TEXT, "linked": TEXT}


def split_of(family):
    """Give a family of records its split, by its name alone."""
    seed = TURNS["draw"]["seed"]
    digest = hashlib.sha256(f"{seed}:{family}".encode()).digest()
    place = int.from_bytes(digest[:8], "big") / 2**64
    for split in SPLITS:
        place -= TURNS["draw"]["families"][split]
        if place < 0:
            return split
    return SPLITS[-1]


# Budgets, price lists and lists of forms have no subject that people ask for.
DULL = re.compile(
    r"預算|決算|會計|統計表|實價登錄|公告|計畫書|名冊|目錄|對照表|"
    r"NOS Hydrographic Survey"
)
# In the English catalogs, some publishers are names of persons, of map series
# or of the program that collects the entries. Nobody asks for these.
OFFICE = re.compile(
    r"\w .*(Administration|Bureau|Commission|Corporation|Laboratory)$"
    r"|^(Bureau|Centers?|Department|Division|Library|National Center|Office)"
    r" .*(for|of) |^\w+ .*(Agency|Board|Institute|Service)$"
)


def usable(row):
    return (
        row["source"] in SOURCES
        and row["usable"]
        and row["title"]
        and not DULL.search(row["title"])
    )


def drawn(pool, wanted):
    """Draw one record of each family, half of them in Chinese.

    `wanted` says how many records each split needs.
    """
    rng = random.Random(TURNS["draw"]["seed"])
    order = sorted((row for row in pool if usable(row)), key=lambda r: r["id"])
    rng.shuffle(order)
    left = {
        (split, chinese): count // 2 + 1
        for split, count in wanted.items()
        for chinese in (True, False)
    }
    seen, found = set(), []
    for row in order:
        kind = split_of(row["family"]), SOURCES[row["source"]]
        if row["family"] in seen or not left.get(kind):
            continue
        seen.add(row["family"])
        left[kind] -= 1
        found.append(row)
    return found


def shape(text, chinese):
    """Say whether a phrase is short, and in the right language."""
    if not text or re.search(r"[\d\"《》「」()（）,，。:：;；/]", text):
        return False
    if chinese:
        return bool(HAN.search(text)) and len(text) <= 14
    return not HAN.search(text) and len(text.split()) <= 7


def _alone(text):
    """Say whether the site finds the subject, and only that, in a phrase."""
    turn = site.Turn(text)
    reply = {"topic": text, "kind": "new_search", "roles": {}}
    try:
        read = site.reading(turn)
        if read.condition_mentions:
            return False
        found = site.outcome(turn, read, site.compact(reply))
    except ValueError:
        return False
    return same_text(found.search.topic, text)


def wrong(value, row):
    """Return why the phrases can't be used, or None."""
    chinese = SOURCES[row["source"]]
    if value is None:
        return "no reply"
    texts = [value[name].strip() for name in FIELDS]
    subject, part, linked = texts
    if not all(shape(text, chinese) for text in texts):
        return "shape"
    if any(f'"{text}"' in SYSTEM for text in texts):
        return "copied from the examples"
    record = f"{row['title']}\n{row['notes']}".casefold()
    words = re.escape(subject.casefold())
    if not re.search(words if chinese else rf"\b{words}\b", record):
        return "not in the record"
    if part in subject or same_text(subject, linked):
        return "says it twice"
    return None if all(map(_alone, texts)) else "the site reads more in it"


def ask(model, row):
    """Return the phrases of a record, or why there are none."""
    chinese = SOURCES[row["source"]]
    record = {
        "title": row["title"],
        "description": row["notes"][:900],
        "write in": "Traditional Chinese" if chinese else "English",
    }
    value = model.ask(SYSTEM, record, FIELDS)
    if why := wrong(value, row):
        return None, why
    return {name: value[name].strip() for name in FIELDS}, None


def publishers(pool):
    """Return publishers that the site reads as one, for each language."""
    names = {
        (row["publisher"], SOURCES[row["source"]])
        for row in pool
        if usable(row) and row["source"] != "datacite"
    }
    return {
        chinese: sorted(
            name
            for name, language in names
            if language == chinese and _is_publisher(name, chinese)
        )
        for chinese in (True, False)
    }


def _is_publisher(name, chinese):
    if len(name) > 40 or not re.fullmatch(r"[\w ]+", name) or "_" in name:
        return False
    if re.search(r"\d", name) or not (chinese or OFFICE.search(name)):
        return False
    text = f"由{name}發布的" if chinese else f"published by {name}"
    read = site.reading(site.Turn(text, publishers=(name,)))
    found = [(item.field, item.values) for item in read.condition_mentions]
    return found == [("publisher", (name,))]


def load_pool(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]
