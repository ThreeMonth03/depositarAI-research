"""Read messages and replies with the code of the product.

This is the only module that imports the product's conversation code. It
needs the source folder of the product in PYTHONPATH, at the commit that the
settings name, and Python 3.13.
"""

# The checks of this repository don't install that source.
# pyright: reportMissingImports=false

import json
import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

from depositarai.api.conversation import planning
from depositarai.api.conversation.catalog_counts import (
    catalog_kinds,
    misread_count,
)
from depositarai.api.conversation.cues import stated_rank
from depositarai.api.conversation.message import ReadMessage
from depositarai.api.conversation.turn import ask
from depositarai.api.conversation.turn.apply import apply_roles
from depositarai.api.conversation.turn.roles import (
    COUNT_KINDS,
)
from depositarai.api.conversation.turn.wording import subject_refusals
from depositarai.api.conversation.wire.types import (
    SearchState,
    TurnRequest,
)
from depositarai.catalog.bundle import CatalogBundle
from depositarai.catalog.publishers import names_from_labels

from reader.turns.settings import TURNS
from reader.turns.shown import plain

# A small catalog that has these values. The site then knows their names, as
# it knows those of its own catalog.
HELD = {
    "language": frozenset({"zho", "eng"}),
    "licence": frozenset({"cc-by", "cc-by-nc-sa", "cc-zero", "twogd"}),
}


def _labels():
    """Return them in the form of this version, or nothing for an old one."""
    names = getattr(CatalogBundle, "condition_names", None)
    if names is None:
        return {}
    small = SimpleNamespace(condition_values=HELD, documents=())
    return {"labels": names.func(small)}


def _has(name):
    return find_spec(f"depositarai.api.conversation.turn.{name}") is not None


LABELS = _labels()
if _has("limits"):
    from depositarai.api.conversation.turn.limits import _FIELDS
else:  # An older version doesn't ask about the filters in force.
    _FIELDS = {}
# A later version reads the replies in a module of its own.
if _has("reply"):
    from depositarai.api.conversation.turn import reply as replies
else:
    replies = ask
LIMITS = "limits" in replies.Reply.__dataclass_fields__
ATTEMPT = planning._Attempt if _has("reply") else planning._Try


def source():
    """Return the commit of the product that is in use.

    :raises ValueError: if it isn't the one of the settings, or was changed.
    """
    folder = Path(ask.__file__).parent

    def git(*arguments):
        command = ["git", "-C", str(folder), *arguments]
        done = subprocess.run(command, check=True, capture_output=True)
        return done.stdout.decode().strip()

    found = git("rev-parse", "HEAD")
    if not found.startswith(TURNS["product"]["commit"]):
        raise ValueError(f"the settings don't name the product's {found}")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("the product's source has changes")
    return found


class Turn(NamedTuple):
    """One message, and what the visitor had on the page before it."""

    message: str
    search: SearchState = SearchState()
    earlier: tuple[SearchState, ...] = ()
    shown: tuple[str, ...] = ()
    publishers: tuple[str, ...] = ()  # those that the catalog has

    @property
    def titles(self):
        return dict(enumerate(self.shown, 1))


class Outcome(NamedTuple):
    """What a reply does: the next search, or a question about a dataset."""

    kind: str
    search: SearchState
    record: int | None
    notices: tuple[str, ...]
    placed: dict  # what became of each condition, by its number


class Prompt(NamedTuple):
    system: str
    user: str
    schema: dict


class _Kept:
    """Stand in for the model client, and keep what the site would send."""

    def generate(self, prompt, query, schema, **_options):
        return Prompt(prompt, query, schema)


def reading(turn):
    """Find the conditions of the message, as the site does."""
    request = TurnRequest(query=turn.message, state=turn.search)
    return ReadMessage.read_conditions(
        request,
        supports_place=True,
        empty_choices=(),
        publisher_names=names_from_labels(turn.publishers),
        **LABELS,
    )


def slots(turn, read):
    """Number the conditions that need a role."""
    return ask.planner_slots(
        read.condition_mentions, read.state, *turn.earlier
    )


def _kinds(turn):
    return catalog_kinds(turn.search, turn.shown)


def prompt(turn, read):
    """Return the texts and the schema that the site sends for a message."""
    request = ask.planner_request(
        turn.message,
        read.state,
        read.condition_mentions,
        shown=turn.titles,
        before=ask.Before(searches=turn.earlier),
        allowed=_kinds(turn),
    )
    return ask.generate(_Kept(), request)


def _site(turn):
    """Give the product what it needs to read a message a second time."""
    facets = SimpleNamespace(
        supports_place=True, empty_choices=(), bundle=None
    )
    return SimpleNamespace(
        request=TurnRequest(query=turn.message, state=turn.search),
        retrieval=SimpleNamespace(facets=facets),
    )


def _search(schema):
    """Return the form of the reply that has a search."""
    forms = schema.get("anyOf", [schema])
    return next(one for one in forms if "kind" in one["properties"])


def fields(schema):
    """Name the fields of a reply with a search, in their order."""
    return list(_search(schema)["properties"])


def limits(schema):
    """Name the filters in force that a reply decides about, if any.

    Return the site's own name for the label of each.
    """
    known = _search(schema)["properties"]
    asked = known.get("limits", {}).get("properties", {})
    return {label: _FIELDS[label] for label in asked}


def outcome(turn, read, reply):
    """Return what the site makes of a reply.

    :raises ValueError: if the site can't use the reply, or asks again.
    """
    mentions = read.condition_mentions
    said = replies.read_reply(
        reply,
        turn.message,
        read.state,
        mentions,
        turn.titles,
        replies.Reading(_kinds(turn), earlier=turn.earlier),
    )
    first = ATTEMPT(turn.titles)
    doubt = planning._doubt(said, first, turn.message, read.state, mentions)
    if hasattr(said, "mentions"):
        # Names that aren't conditions are left out, and the others get new
        # numbers in the roles.
        read = read.with_mentions(turn.message, said.mentions)
    request = _site(turn).request
    if doubt or said.left_out or misread_count(request, read, said):
        raise ValueError("the site would ask again")
    said = planning._as_edit(said, read.state, read.edits_only)
    before, roles = read.state, said.roles
    if said.base:
        read, roles = ReadMessage.read_again(
            _site(turn), read, roles, said.base
        )
        before = said.base
    roles = replies.fitted_roles(roles, read.condition_mentions, read.state)
    kind = said.kind
    if kind in COUNT_KINDS:  # what the site counts
        kind = "refine" if before.has_search else "new_search"
    more = {"limits": said.limits} if LIMITS else {}
    applied = apply_roles(
        before, read.condition_mentions, roles, said.topic, kind, **more
    )
    record = getattr(said, "record", None)
    if said.kind == "record_question" and turn.shown:
        # The site finds "the second one" by itself, whatever the reply says.
        record = stated_rank(turn.message) or record
    placed = {
        (item.field, item.span): applied.placed.get(str(number))
        for number, item in enumerate(read.condition_mentions, 1)
    }
    return Outcome(said.kind, applied.state, record, applied.notices, placed)


def conditions(turn, read, roles, placed):
    """Say what the site offered for each condition, and what it did."""
    asked, found = slots(turn, read), []
    searches = (read.state, *turn.earlier)
    for number, item in enumerate(read.condition_mentions, 1):
        key = str(number)
        offered = ask.offered_roles(item, searches) if key in asked else ()
        found.append(
            {
                "number": number,
                "field": item.field,
                "text": item.text,
                "span": list(item.span),
                "values": list(item.values),
                "cue": item.cue,
                "offered": list(offered),
                "role": roles.get(key, "settled by its wording"),
                "placed": placed.get((item.field, item.span)),
            }
        )
    return found


def refuses(message, topic):
    """Say whether a message says that it doesn't want a subject."""
    topic = plain(topic)
    refused = [
        plain(message[start:end])
        for (start, end), _ in subject_refusals(message)
    ]
    return any(one and (one in topic or topic in one) for one in refused)


def compact(reply):
    """Write a reply as the examples of the prompt do."""
    return json.dumps(reply, ensure_ascii=False, separators=(",", ":"))


def _can():
    """Find out which of the later ways this version can read."""
    office = "農業部"
    read = reading(Turn(f"蜂箱溫度，{office}的", publishers=(office,)))
    year = {"time": {"start": "2011", "end": "2011", "role": "coverage"}}
    after = Turn("換成蜂箱濕度呢", SearchState(topic="海藻", **year))
    known = {"topic": "蜂箱濕度", "kind": "replace", "record": None}
    known |= {"roles": {}, "limits": {"period": "keep"}}
    asked = prompt(after, reading(after))
    said = compact({name: known[name] for name in fields(asked.schema)})
    found = {
        "replace": bool(outcome(after, reading(after), said).search.time),
        "names": any(m.field == "publisher" for m in read.condition_mentions),
        "limits": LIMITS,
    }
    return frozenset(name for name, able in found.items() if able)


CAN = _can()
