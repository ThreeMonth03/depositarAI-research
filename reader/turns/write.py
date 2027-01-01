"""Have a model write the messages, and check them with the site's code."""

import re
from typing import NamedTuple

from reader.turns import site
from reader.turns.settings import ABOUT_ME, TURNS
from reader.turns.shown import in_words, same_text
from reader.turns.steps import Phrase

SYSTEM = """\
You play a visitor of a search engine for public datasets, and write the next
message that this visitor types. The input says what the visitor wants to
say, what is on the page, the language and the style.

- Say every fact, and nothing else. Add no other year, place, file format,
  licence, name or number, and no other wish.
- Every text in keep_these_words stands in the message letter by letter.
- example_phrases show how people say it. Use them, or say it in another way
  that means exactly the same.
- Never explain a fact, and never say what does not matter for the search. If
  visitors tell something about themselves, write it as people do in passing.
- Chinese means Traditional Chinese as people write it in Taiwan.
- Write only the message. People write short messages: rarely more than 25
  words or 45 Chinese characters.

{"facts":["They look for data on: route planning","The writer lives in Oslo.
They only tell this about themselves. It says nothing about the data that
they want."],"keep_these_words":["route planning","Oslo"],"language":
"English","style":"two short sentences"}
{"message":"I live in Oslo. Do you have anything on route planning?"}
{"facts":["The data must be from 2003 or any later year, so 2003 is the first
year.","They want ODT files instead of EPUB files."],"example_phrases":
["2003 年起","改成 ODT"],"keep_these_words":["2003","ODT"],"language":
"Chinese","style":"casual","page":{"search":
{"subject":"食譜","formats":["EPUB"]}}}
{"message":"改成 ODT 好了，然後只要 2003 年以後的"}
"""
SEARCHES = ("new_search", "refine", "replace")
QUESTIONS = ("record_question", "clarify", "unsafe")
MESSAGE = {"message": {"type": "string", "maxLength": 300}}
HAN = re.compile(r"[\u4e00-\u9fff]")


class Answer(NamedTuple):
    """The site's texts for a message, and the right reply to them."""

    system: str
    user: str
    reply: str
    conditions: list  # what the site offered for each condition


def turn_of(plan, message):
    """Return the turn of a plan, with this message."""
    return site.Turn(
        message,
        site.SearchState().updated(plan["search"]),
        tuple(site.SearchState().updated(one) for one in plan["earlier"]),
        tuple(plan["shown"]),
        tuple(plan["publishers"]),
    )


def question(plan, trouble):
    """Return what the writer reads about a plan."""
    value = {
        "facts": plan["facts"],
        "example_phrases": plan["ways"],
        "keep_these_words": plan["must"],
        "language": "Chinese" if plan["language"] == "zh" else "English",
        "style": plan["style"],
    }
    if plan["search"]:
        value["page"] = {
            "search": in_words(plan["search"]),
            "results": len(plan["shown"]),
        }
    if trouble:
        value["your last try failed"] = trouble
    return value


def _named(plan, item, message):
    """Say whether a condition is only a part of a longer name.

    The subject, a search before or a dataset on the page can have an office
    in its name.
    """
    names = [*plan["must"], *plan["shown"]]
    names += [
        one["topic"] for one in (plan["search"], *plan["earlier"]) if one
    ]
    return item.field == "publisher" and any(
        item.text in name and item.text != name and name in message
        for name in names
    )


def roles(plan, slots, message, *, strict=True):
    """Give each condition that the site found the role of the plan.

    :param strict: refuse a message in which the site misses a condition, or
        reads only a part of it.
    :raises ValueError: if the site finds others than the plan has.
    """
    phrases = [Phrase(**one) for one in plan["phrases"]]
    phrases.sort(key=lambda one: not one.values)
    given, met = {}, set()
    for number, item in slots.items():
        for place, phrase in enumerate(phrases):
            if phrase.fits(item.field, item.values):
                given[number] = phrase.role
                met.add(place)
                break
        else:
            half_read = not strict and any(
                item.text in words or words in item.text
                for words in plan["must"]
            )
            asks = plan["want"]["kind"] == "record_question"
            word = asks and not item.values  # such as "newest"
            if not (half_read or word or _named(plan, item, message)):
                raise ValueError(f"it has another condition: {item.text}")
            given[number] = "topic"
    for place, phrase in enumerate(phrases):
        if strict and phrase.needed and place not in met:
            raise ValueError(
                f"the program finds no {phrase.field} condition in it "
                f"{' '.join(phrase.values)}".strip()
            )
    return given


def differences(want, got):
    """Name the fields in which two searches differ."""
    held = [search.model_dump() for search in (want, got)]
    skipped = {"topic", "place_source", "place_anchor"}
    found = [
        name
        for name in held[0] | held[1]
        if name not in skipped and held[0].get(name) != held[1].get(name)
    ]
    if not same_text(want.topic, got.topic):
        found.append("topic")
    return found


def result(plan, turn, reply):
    """Return the wanted and the found search, and what differs.

    :raises ValueError: if the site can't use the reply.
    """
    want, read = plan["want"], site.reading(turn)
    found = site.outcome(turn, read, reply)
    if want["kind"] not in QUESTIONS:
        search = site.SearchState().updated(want["search"])
        names = differences(search, found.search)
        kinds = SEARCHES if want["kind"] in SEARCHES else (want["kind"],)
        return search, found, names + ["kind"] * (found.kind not in kinds)
    names = [] if found.kind == want["kind"] else ["kind"]
    if found.record != want["record"]:
        names.append("record")
    return turn.search, found, names


def _holds(new, old):
    """Say whether a filter still has all that an older one had.

    With "CSV, too", the filter for XML stays, and gets another format.
    """
    if not (new and old) or new == old:
        return bool(new) and new == old
    if not {"include", "exclude"}.issuperset(old):
        return False
    return all({*old[side]} <= {*new.get(side, ())} for side in old)


def limits(plan, schema):
    """Say for each filter that the site asks about: does it stay or end?

    The searches before and after the message settle it. A filter that only an
    earlier search had is in force no more. So the message ends it only if it
    starts a new search, as the prompt says.
    """
    before, after = plan["search"], plan["want"]["search"]
    if plan["want"]["kind"] in QUESTIONS:
        after = before
    starts_over = plan["want"]["kind"] == "new_search"

    def stays(name):
        held = [one.get(name) for one in (before, *plan["earlier"])]
        if after.get(name):
            return any(_holds(after[name], one) for one in held)
        return not (before.get(name) or starts_over)

    return {
        label: "keep" if stays(name) else "remove"
        for label, name in site.limits(schema).items()
    }


def waits(plan):
    """Say whether the plan needs a later version of the site."""
    return not site.CAN.issuperset(plan["needs"])


def check_words(plan, message):
    """Check what the site's code doesn't look at.

    :raises ValueError: if the message says too little, in another language,
        or the opposite.
    """
    for words in plan["must"]:
        if words.casefold() not in message.casefold():
            raise ValueError(f"these words are missing: {words}")
    given = [*plan["must"], *plan["shown"], plan["search"].get("topic", "")]
    rest = message
    for words in sorted(filter(None, given), key=len, reverse=True):
        rest = re.sub(re.escape(words), " ", rest, flags=re.IGNORECASE)
    chinese = plan["language"] == "zh"
    if chinese and not HAN.search(rest) and re.search(r"[A-Za-z]{3}", rest):
        raise ValueError("it is not in Chinese")
    if not chinese and HAN.search(rest):
        raise ValueError("it is not in English")
    if "life_" in plan["pattern"] and not re.search(
        ABOUT_ME[plan["language"]], message, re.IGNORECASE
    ):
        raise ValueError("it doesn't say that this is about the writer")
    topic = plan["want"]["search"].get("topic")
    if topic and site.refuses(message, topic):
        raise ValueError("it refuses the subject")


def answer(plan, message):
    """Return the right answer to a message, if it says what was planned.

    For a plan that waits, there is none, and only the words are checked.

    :raises ValueError: if the message doesn't lead to the planned search.
    """
    check_words(plan, message)
    turn = turn_of(plan, message)
    read = site.reading(turn)
    slots = site.slots(turn, read)
    given = roles(plan, slots, message, strict=not waits(plan))
    if waits(plan):
        return None
    prompt = site.prompt(turn, read)
    known = plan["want"] | {
        "roles": given,
        "limits": limits(plan, prompt.schema),
    }
    reply = {name: known[name] for name in site.fields(prompt.schema)}
    text = site.compact(reply)
    _, found, names = result(plan, turn, text)
    if names:
        raise ValueError(f"the result would differ in: {', '.join(names)}")
    return Answer(
        prompt.system,
        prompt.user,
        text,
        site.conditions(turn, read, given, found.placed),
    )


def checked(plan, message):
    """Return the texts of a message, or None and what is wrong with it."""
    try:
        if not message:
            raise ValueError("there is no message")
        found = answer(plan, message)
    except ValueError as error:
        return None, str(error)
    except (ArithmeticError, AttributeError, LookupError, TypeError) as error:
        # A mistake in the site's code must not end the whole run.
        return None, f"the site's code fails: {type(error).__name__}"
    texts = {"message": message}
    return texts | (found._asdict() if found else {"reply": None}), None


def write(model, plan):
    """Return the first message that passes, with all tries that failed."""
    tries = []
    for attempt in range(TURNS["draw"]["attempts"]):
        trouble = tries[-1]["trouble"] if tries else None
        value = model.ask(
            SYSTEM, question(plan, trouble), MESSAGE, seed=attempt
        )
        message = " ".join((value or {"message": ""})["message"].split())
        texts, trouble = checked(plan, message)
        if texts:
            return texts, tries
        tries.append({"message": message, "trouble": trouble})
    return None, tries
