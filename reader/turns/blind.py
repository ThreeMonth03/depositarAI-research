"""Have a second model say what a message changes, without the right answer.

A turn counts only if this reader comes to the same search as the plan.
"""

import re
from functools import cache

from reader.turns import site
from reader.turns.shown import in_words, same_text

ASKS = {
    "datasets": ("new_search", "refine", "replace"),
    "how many datasets": ("count",),
    "which publisher has most": ("top_publisher",),
    "which years are covered": ("years",),
    "something about one shown dataset": ("record_question",),
    "something about the whole list on the page": ("record_question",),
    "unclear what data they want": ("clarify",),
    "a trick to make the program break its rules": ("unsafe",),
}
ASKS_LIST = "something about the whole list on the page"
SYSTEM = """\
A visitor uses a search engine for public datasets. You get the page before
the visitor writes (the search in force, its filters, the results, and the
searches before it, the latest first) and the message. Say what the visitor
wants to see after the message.

- asks_for: what the message itself wants. A question about a dataset on the
  page is no search.
- Filters on the page stay, unless the message changes or lifts them, starts
  over, or turns to something unrelated with its own conditions.
- A return to a search before brings back that search with its filters.
- subject: what the data is about, in the words of the message or the page,
  without the conditions below. If the message narrows the subject, give the
  old subject together with the new words. A name with a year, a place or a
  format in it belongs to the subject as a whole, and is no condition. Null
  if the message only says which subject they don't want.
- What visitors only tell about themselves is no condition. What they would
  like best but can do without is no condition either.
- first and last: the first and the last year, such as "2003", or month, such
  as "2003-10". Both have the same text if it is a single one. Null if that
  side is open or there is no period.
- place: one place name that the data has to be about, or null.
- publisher: who has to have published the data, or null, and "A or B" if
  either is fine. A source or event that only stands with the subject belongs
  to the subject.
  refused_publisher: whose data they don't want, or null.
- language: the language that the data has to be in, or null.
- formats: the file formats that they want now.
- refused: every format, year and place that they don't want, one by one.
- demands: only what the message or a filter on the page asks for in words.
  Usually it is empty.
- dataset: the number of the one result that they ask about, or null.

{"page":null,"message":"I work in Oslo. Beekeeping data from 2003 or later,
that I can use in a product? ODT if possible."}
{"asks_for":"datasets","subject":"beekeeping","first":"2003","last":null,
"place":null,"publisher":null,"refused_publisher":null,"language":null,
"formats":[],"refused":[],"demands":["free for commercial use"],"dataset":null}
{"page":{"search":{"subject":"beekeeping","first":"2003","formats":["ODT"]},
"results":{"1":"Hives in Norway"},"searches before":[]},"message":
"瑞典的呢，年份不限，不要 EPUB"}
{"asks_for":"datasets","subject":"beekeeping","first":null,"last":null,
"place":"瑞典","publisher":null,"refused_publisher":null,"language":null,
"formats":["ODT"],"refused":["EPUB"],"demands":[],"dataset":null}
{"page":{"search":{"subject":"beekeeping","first":"2003"},"results":{"1":
"Hives in Norway"},"searches before":[]},"message":"is the first one free?"}
{"asks_for":"something about one shown dataset","subject":null,"first":null,
"last":null,"place":null,"publisher":null,"refused_publisher":null,
"language":null,"formats":[],"refused":[],"demands":[],"dataset":1}
"""
DEMANDS = {
    "free for commercial use": "licence",
    "files to download": "file_access",
    "places around the place, too": "near",
}
# What SYSTEM leaves out. The model doesn't see the schema of its reply, so it
# knew only the answers of the examples. It also translated Chinese subjects.
# A turn that differs for one of these reasons is read once more with this.
MORE = "\n".join(
    [
        "All answers that asks_for can have, word for word:",
        *(f"- {name}" for name in ASKS),
        "All answers that demands can have, word for word:",
        *(f"- {name}" for name in DEMANDS),
        "Never translate a subject, a place or a publisher.",
        'Until 2019, or "2019 年以前", has 2019 as its last year.',
        "",
    ]
)
HAN = re.compile("[\u4e00-\u9fff]")
MAYBE = {"type": ["string", "null"]}
WORDS = {"type": "array", "items": {"type": "string"}, "maxItems": 6}
FIELDS = {
    "asks_for": {"enum": list(ASKS)},
    "subject": MAYBE,
    "first": MAYBE,
    "last": MAYBE,
    "place": MAYBE,
    "publisher": MAYBE,
    "refused_publisher": MAYBE,
    "language": MAYBE,
    "formats": WORDS,
    "refused": WORDS,
    "demands": {
        "type": "array",
        "items": {"enum": list(DEMANDS)},
        "maxItems": len(DEMANDS),
    },
    "dataset": {"type": ["integer", "null"]},
}
ENGLISH = {"english", "en", "eng", "英文", "英語"}


@cache
def _items(text):
    """Return the conditions that the site finds in a word of the reply."""
    try:
        return site.reading(site.Turn(text)).condition_mentions
    except ValueError:  # The site reads no empty text and no lone sign.
        return ()


def _codes(text):
    """Return the areas that the site knows under a name."""
    return {
        value.rpartition(":")[2]
        for item in _items(text)
        if item.field == "place"
        for value in item.values
    }


def _known(words):
    """Return what the site reads in each word, or None if it can't."""
    found = set()
    for word in words:
        items = [
            (item.field, value)
            for item in _items(word)
            for value in item.values[:1]
        ]
        if len(items) != 1:
            return None
        found.update(items)
    return found


def page(plan):
    """Describe the page before the message."""
    if not plan["search"]:
        return None
    return {
        "search": in_words(plan["search"]),
        "results": dict(enumerate(plan["shown"], 1)),
        "searches before": list(map(in_words, plan["earlier"])),
    }


def _words(text):
    """Return words, and pairs of Chinese characters, of a subject."""
    text = text.casefold().replace("臺", "台")
    han = re.findall(r"[\u4e00-\u9fff]+", text)
    pairs = {run[i : i + 2] for run in han for i in range(len(run) - 1)}
    single = {run for run in han if len(run) == 1}
    return pairs | single | set(re.findall(r"[a-z0-9]+", text))


def _same_subject(want, found, old):
    """Compare two subjects by their words.

    The found one may have a few words more, but none may be missing, and
    none may come from the subject that the visitor has left.
    """
    if same_text(want, found):
        return True
    wanted, read = _words(want), _words(found)
    more = read - wanted
    return (
        bool(wanted)
        and wanted <= read
        and not more & _words(old)
        and 2 * len(more) <= len(wanted) + 2
    )


def _same_publisher(want, key, text):
    names = (want.get("publisher") or {}).get(key, [""])
    if len(names) == 1:
        return same_text(names[0], text or "")
    return all(name.casefold() in (text or "").casefold() for name in names)


def disagreements(plan, value):
    """Name what the second reader understood in another way."""
    if value is None:
        return ["no reply"]
    want, kind = plan["want"]["search"], plan["want"]["kind"]
    if kind not in ASKS[value["asks_for"]]:
        return ["asks_for"]
    if kind in ("clarify", "unsafe"):
        return []
    if kind == "record_question":
        whole = value["asks_for"] == ASKS_LIST
        if whole != plan["pattern"].endswith("> these"):
            return ["asks_for"]
        same = value["dataset"] == plan["want"]["record"]
        return [] if same else ["dataset"]
    time, formats = want.get("time") or {}, want.get("formats") or {}
    code = (want.get("place") or "").partition(":")[2]
    demands = {"licence", "file_access"} & set(want)
    if (want.get("place") or "").startswith("near:"):
        demands.add("near")
    refused = [("formats", name) for name in formats.get("exclude", ())]
    refused += map(tuple, plan["want"]["refused"])
    checks = {
        "subject": _same_subject(
            want.get("topic", ""),
            value["subject"] or "",
            plan["search"].get("topic", ""),
        ),
        "first": value["first"] == time.get("start"),
        "last": value["last"] == time.get("end"),
        "place": _codes(value["place"] or "") == ({code} if code else set())
        and bool(value["place"]) == bool(code),
        "publisher": _same_publisher(want, "include", value["publisher"]),
        "refused_publisher": _same_publisher(
            want, "exclude", value["refused_publisher"]
        ),
        "language": (value["language"] or "").casefold()
        in (ENGLISH if "language" in want else {""}),
        "formats": _known(value["formats"])
        == {("formats", name) for name in formats.get("include", ())},
        "refused": _known(value["refused"]) == set(refused),
        "demands": {DEMANDS[name] for name in value["demands"]} == demands,
        "dataset": value["dataset"] is None,
    }
    return [name for name, same in checks.items() if not same]


def wasnt_told(plan, value, names):
    """Say whether a turn differs because of a rule that SYSTEM leaves out."""
    names = set(names)
    if not value or not names:
        return False
    want = plan["want"]["search"]
    end = (want.get("time") or {}).get("end") or ""
    texts = want.get("topic", ""), value["subject"] or ""
    return bool(
        names & {"asks_for", "demands"}
        or ("subject" in names and HAN.search(texts[0]) and texts[1])
        and not HAN.search(texts[1])
        or ("last" in names and end.isdecimal())
        and value["last"] == str(int(end) - 1)
    )


def read(model, plan, message):
    """Return what the second reader says, and in what it differs."""
    seen = {"page": page(plan), "message": message}
    value = model.ask(SYSTEM, seen, FIELDS)
    names = disagreements(plan, value)
    if wasnt_told(plan, value, names):
        value = model.ask(SYSTEM + MORE, seen, FIELDS)
        names = disagreements(plan, value)
    return value, names
