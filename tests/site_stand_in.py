"""A small stand-in for the site's code, which the tests don't install.

It knows years, two file formats and "any year". A reply works as on the site.
"""

import json
import os
import re
import sys
import types
from pathlib import Path
from typing import NamedTuple

# The wordings aren't public, so the tests have some of their own.
os.environ.setdefault(
    "TURNS_WORDINGS", str(Path(__file__).with_name("turns_wordings.toml"))
)


class State(dict):
    """A search, with the few methods that the programs use."""

    def updated(self, patch):
        return State({**self, **patch})

    def model_dump(self, **_options):
        return dict(self)

    @property
    def topic(self):
        return self.get("topic", "")

    @property
    def place(self):
        return self.get("place")


class Turn(NamedTuple):
    message: str
    search: State = State()
    earlier: tuple = ()
    shown: tuple = ()
    publishers: tuple = ()


class Item(NamedTuple):
    field: str
    text: str
    values: tuple


class Read(NamedTuple):
    condition_mentions: tuple


class Prompt(NamedTuple):
    system: str
    user: str
    schema: dict


class Outcome(NamedTuple):
    kind: str
    search: State
    record: int | None
    placed: dict = {}  # noqa: RUF012 (nobody changes it)


CAN = frozenset({"names"})
PATTERNS = (
    ("time", r"any year"),
    ("time", r"\b(?:19|20)\d\d(?:-\d\d)?\b"),
    ("formats", r"CSV|JSON"),
)


def reading(turn):
    found = []
    for field, pattern in PATTERNS:
        for match in re.finditer(pattern, turn.message):
            values = () if match[0] == "any year" else (match[0],)
            found.append(Item(field, match[0], values))
    return Read(tuple(found))


def slots(_turn, read):
    return {str(n): item for n, item in enumerate(read.condition_mentions, 1)}


def conditions(_turn, read, roles, _placed):
    return [
        {
            "field": item.field,
            "text": item.text,
            "offered": ["include", "remove"],
            "role": roles[str(number)],
        }
        for number, item in enumerate(read.condition_mentions, 1)
    ]


def refuses(message, topic):
    return f"not {topic}" in message


def limits(_schema):
    return {}


def fields(schema):
    return list(schema["properties"])


def prompt(turn, read):
    names = ["topic", "kind", "record", "roles"]
    if not turn.shown:
        names.remove("record")
    schema = {"properties": dict.fromkeys(names)}
    return Prompt("read it", json.dumps({"message": turn.message}), schema)


def outcome(turn, read, reply):
    said = json.loads(reply)
    if said is None:
        raise ValueError("this is no reply")
    fresh = said["kind"] in ("new_search", "count")
    search = State() if fresh else State(turn.search)
    if said["topic"]:
        search["topic"] = said["topic"]
    for number, role in said["roles"].items():
        item = read.condition_mentions[int(number) - 1]
        if role == "remove":
            search.pop(item.field)
        elif role == "include" and item.field == "time":
            year = item.values[0]
            search["time"] = {"start": year, "end": year, "role": "coverage"}
        elif role == "include":
            search["formats"] = {"include": [item.values[0]]}
    return Outcome(said["kind"], search, said.get("record"))


def compact(reply):
    return json.dumps(reply, ensure_ascii=False, separators=(",", ":"))


def source():
    return "c0ffee"


def install():
    """Put the stand-in where the programs import the site's code.

    All tests share the first one, since the programs keep it.
    """
    held = sys.modules.get("reader.turns.site")
    if hasattr(held, "install"):
        return
    module = types.ModuleType("reader.turns.site")
    own = {k: v for k, v in globals().items() if not k.startswith("__")}
    vars(module).update(own, SearchState=State)
    sys.modules["reader.turns.site"] = module
    import reader.turns

    reader.turns.site = module
