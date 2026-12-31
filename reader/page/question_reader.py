"""Build the request that the question reader was trained with.

It needs Python 3.10 or later, and the file prompts.json beside it. A program
of yours finds the conditions in the message first. The page says how.
"""

import json
from collections.abc import Mapping
from pathlib import Path

PROMPTS = json.loads(
    Path(__file__).with_name("prompts.json").read_text("utf-8")
)
LONGEST_TOPIC = 256  # characters


def _closed(fields):
    """Return the schema of an object with exactly these fields."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [*fields],
        "properties": fields,
    }


def _choice(values, kind="string"):
    return {"type": kind, "enum": [*values]}


def _or_null(schema):
    return {"anyOf": [{"type": "null"}, schema]}


def _kinds(search, shown):
    """Return what a message may ask for, by what is on the page."""
    kinds = ["clarify", "new_search"]
    kinds += ["refine", "replace"] if search else []
    kinds += ["record_question"] if shown else []
    kinds.append("unsafe")
    if search:
        return [*kinds, "count"]
    return kinds if shown else [*kinds, "count", "top_publisher", "years"]


def _schema(kinds, conditions, search, earlier, numbers, open_filters):
    """Let the reply only choose what the request offers.

    :param numbers: those of the datasets that the reply can name.
    """
    roles = {n: _choice(one["roles"]) for n, one in conditions.items()}

    def form(kinds, topic):
        fields = {"topic": topic, "kind": _choice(kinds)}
        if earlier:
            back = range(1, len(earlier) + 1)
            fields["back_to"] = _or_null(_choice(back, "integer"))
        if numbers:
            fields["record"] = _or_null(_choice(numbers, "integer"))
        fields["roles"] = _closed(roles)
        if open_filters:
            keep = _choice(["keep", "remove"])
            fields["limits"] = _closed(dict.fromkeys(open_filters, keep))
        return _closed(fields)

    topic = {"type": "string", "minLength": 1, "maxLength": LONGEST_TOPIC}
    if conditions or search or "record_question" in kinds:
        return form(kinds, _or_null(topic))
    # A first search without a condition needs a topic.
    others = [kind for kind in kinds if kind != "new_search"]
    first = form(others, _or_null(topic)), form(["new_search"], topic)
    return {"anyOf": [*first]}


def request(
    message,
    conditions=(),
    *,
    search=None,
    open_filters=(),
    shown=(),
    numbered=False,
    earlier=(),
):
    """Return the system text, the user text and the schema of the reply.

    :param message: what the visitor wrote.
    :param conditions: the conditions that your program found in the message,
        each as a field, a phrase and the roles that it can have. They get
        the numbers from 1 on. A dict gives each the number of its key.
    :param search: the search in force, as a dict: its subject and filters.
    :param open_filters: the names of its filters that the message can end
        and that no condition is about.
    :param shown: the titles of the datasets on the page.
    :param numbered: whether the message says the number of a dataset, as in
        "the second one". Your program reads it, and the reply leaves it out.
    :param earlier: the searches before the one in force, the latest first.
    """
    if not isinstance(conditions, Mapping):
        conditions = dict(enumerate(conditions, 1))
    found = {
        str(n): {"field": field, "phrase": phrase, "roles": [*roles]}
        for n, (field, phrase, roles) in conditions.items()
    }
    given = {"search": search or None}
    if earlier:
        given["earlier"] = {str(n): one for n, one in enumerate(earlier, 1)}
    given["shown"] = {str(n): title for n, title in enumerate(shown, 1)}
    given |= {"conditions": found, "message": message}
    kinds = _kinds(search, shown)
    system = PROMPTS["start"]
    for name, used in (
        ("counts", "count" in kinds),
        ("limits", open_filters),
        ("earlier", earlier),
    ):
        system += PROMPTS[name] if used else ""
    numbers = () if numbered else range(1, len(shown) + 1)
    return (
        system,
        json.dumps(given, ensure_ascii=False),
        _schema(kinds, found, search, earlier, numbers, open_filters),
    )
