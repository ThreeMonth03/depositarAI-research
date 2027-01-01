"""Draw the turns before anybody writes them: who asks what, and its answer.

Some plans have a twin: the same change in other words, the opposite change,
or the same message on another page.
"""

import random
from typing import NamedTuple

from reader.turns import site
from reader.turns.settings import LATER, PATTERNS, SPLITS, TURNS, share
from reader.turns.shown import Titles
from reader.turns.steps import Draft, Phrase, Subjects, build

STYLES = (
    "as few words as possible, like search terms",
    "one plain sentence",
    "casual, as in a chat with a friend",
    "a polite question",
    "what they want comes last",
    "what they want comes first",
    "two short sentences",
    "short and a little impatient",
    "a sentence as somebody would say it aloud",
    "in the words of an expert of the field",
)
CHANGES = ("one", "two")  # the groups that change the search in force


def wanted():
    """Return how many turns each split plans."""
    spare = TURNS["draw"]["spare"]
    return {name: round(TURNS["turns"][name] * spare) for name in SPLITS}


def patterns(split, count):
    """Return group, pattern and language, each pattern in both languages."""
    found = []
    for group, many in share(count, TURNS["groups"]).items():
        among = PATTERNS[split][group]
        found += [
            (group, among[number // 2 % len(among)], number % 2 == 0)
            for number in range(many)
        ]
    return found


def in_title(title):
    """Return the years and formats in a title, which are no conditions.

    Return None if the site finds anything else in it.
    """
    found = site.reading(site.Turn(title)).condition_mentions
    if any(item.field not in ("time", "formats") for item in found):
        return None
    return [Phrase(one.field, one.values, "topic", False) for one in found]


def _page(draft, titles):
    """Put datasets on the page, one of them with a name to ask for."""
    if not draft.search:
        return []
    shown = titles.near(draft.search["topic"], random.Random(draft.seed))
    if draft.record and any("{title}" in fact for fact in draft.facts):
        good = [title for title in shown if in_title(title) is not None]
        if not good:
            return None
        title, place = draft.voice.choice(good), draft.record - 1
        other = shown.index(title)
        shown[other], shown[place] = shown[place], title
        draft.phrases += in_title(title)
        draft.facts = [fact.replace("{title}", title) for fact in draft.facts]
    return shown


class Case(NamedTuple):
    """What a plan is drawn from."""

    name: str
    split: str
    group: str
    pattern: str
    chinese: bool
    records: list  # the own subject, and two others
    before: dict | None  # a search in force in the other language
    titles: Titles
    twin: str = ""
    twin_of: str = ""

    def draft(self, can):
        """Draw the turn, with the later ways in `can`."""
        own, *others = map(_subjects, self.records)
        draft = Draft(
            f"{TURNS['draw']['seed']}:{self.twin_of or self.name}",
            self.chinese,
            self.split,
            own,
            others,
            before=_subjects(self.before) if self.before else None,
            can=can,
        )
        if self.twin == "words":
            draft.voice = random.Random(self.name)
        return build(draft, self.pattern)


def _subjects(record):
    return Subjects(**record["phrases"], publisher=record["publisher"])


def row(case, can):
    """Return one planned turn as plain values, or None without a page."""
    draft = case.draft(can)
    shown = _page(draft, case.titles)
    if shown is None:
        return None
    records = [*case.records, *([case.before] if case.before else [])]
    return {
        "name": case.name,
        "split": case.split,
        "group": case.group,
        "pattern": case.pattern,
        "language": "zh" if case.chinese else "en",
        "page_language": "zh" if case.chinese != bool(case.before) else "en",
        "twin": case.twin,
        "twin_of": case.twin_of,
        "needs": sorted(draft.needs),
        "families": [one["family"] for one in records],
        "records": [one["record"] for one in records],
        "style": draft.voice.choice(STYLES),
        "facts": draft.facts,
        "ways": draft.ways,
        "must": draft.must,
        "phrases": [phrase._asdict() for phrase in draft.phrases],
        "search": draft.search,
        "earlier": draft.earlier,
        "shown": shown,
        "publishers": sorted(
            {*draft.offices, *(one["publisher"] for one in records)}
        ),
        "want": {
            "kind": draft.kind,
            "topic": draft.topic,
            "back_to": draft.back_to,
            "record": draft.record,
            "refused": draft.refused,
            "search": draft.want,
        },
    }


# The steps with the opposite answer, and the filter that must not be there.
OPPOSITE = {
    "since": ("until", ""),
    "until": ("since", ""),
    "also_format": ("swap_format", ""),
    "swap_format": ("also_format", ""),
    "format": ("no_format", "format"),
    "no_format": ("format", "format"),
    "year": ("no_year", "year range"),
    "no_year": ("year", ""),
    "place": ("no_place", "place"),
    "no_place": ("place", ""),
    "by": ("no_by", "by"),
    "no_by": ("by", ""),
}
# Steps that say the same on every page, and pages to say them on.
ANYWHERE = frozenset(
    "part linked another correct fresh year place format".split()
)
PAGES = ("+", "year", "format", "place", "year format", "by", "place year")


def _only_in(pattern, split):
    """Say that no other split has a pattern or its combination of steps."""

    def steps(text):
        return sorted(text.partition(" > ")[2].split())

    mine = steps(pattern)
    return not any(
        pattern == other or (len(mine) > 1 and mine == steps(other))
        for name in SPLITS
        if name != split
        for among in PATTERNS[name].values()
        for other in among
    )


def _opposite(pattern):
    """Return the patterns in which one step says the opposite."""
    held, _, steps = pattern.partition(" > ")
    words = steps.split()
    for number, word in enumerate(words):
        other, without = OPPOSITE.get(word, ("", ""))
        if other and not set(without.split()) & set(held.split()):
            changed = [*words[:number], other, *words[number + 1 :]]
            yield f"{held} > {' '.join(changed)}"


def _elsewhere(pattern):
    """Return the patterns with the same message on another page."""
    held, _, steps = pattern.partition(" > ")
    if held != "-" and set(steps.split()) <= ANYWHERE:
        for page in PAGES:
            if page != held:
                yield f"{page} > {steps}"


def twin(case, first):
    """Return a twin of a plan, or None if there is none."""
    rng = random.Random(f"{case.name}:twin")
    kinds = ["words", "opposite", "page"]
    rng.shuffle(kinds)
    for kind in kinds:
        among = {
            "words": [case.pattern],
            "opposite": list(_opposite(case.pattern)),
            "page": list(_elsewhere(case.pattern)),
        }[kind]
        among = [one for one in among if _only_in(one, case.split)]
        if not among:
            continue
        made = row(
            case._replace(
                name=f"{case.name}-{kind}",
                pattern=rng.choice(among),
                twin=kind,
                twin_of=case.name,
            ),
            site.CAN,
        )
        same = made and (made["facts"], made["must"]) == (
            first["facts"],
            first["must"],
        )
        if made and (same or kind == "opposite"):
            return made
    return None


def _drawn(case):
    """Return the plans of one case: for now, for later, and a twin."""
    first = later = row(case, frozenset(LATER))
    made = [first]
    if later and not site.CAN.issuperset(later["needs"]):
        # It waits for a later version, and has a double now.
        first = row(case, site.CAN)
        made = [first, later | {"name": f"{case.name}-later"}]
    rng = random.Random(f"{case.name}:twins")
    if first and rng.random() < TURNS["draw"]["twins"]:
        made.append(twin(case, first))
    return [one for one in made if one]


def _cases(subjects, pool, split, count):
    """Return what the plans of a split are drawn from."""
    held, titles, drawn = {}, {}, patterns(split, count)
    for chinese in (True, False):
        mine = (split, "zh" if chinese else "en")
        held[chinese] = [
            one for one in subjects if (one["split"], one["language"]) == mine
        ]
        subject = {one["phrases"]["subject"] for one in held[chinese]}
        if len(subject) < 3 and any(chinese == one[2] for one in drawn):
            raise ValueError(f"there are too few subjects for {mine}")
        titles[chinese] = Titles(
            one["title"]
            for one in pool
            if (one["split"], one["language"]) == mine
        )
    numbers = {True: 0, False: 0}
    for group, pattern, chinese in drawn:
        number = numbers[chinese]
        numbers[chinese] += 1
        language = "zh" if chinese else "en"
        name = f"{split}-{language}-{number:04}"
        rng = random.Random(f"{TURNS['draw']['seed']}:{name}:records")
        mine = held[chinese]
        own = mine[number % len(mine)]
        crossed = group in CHANGES and rng.random() < TURNS["draw"]["cross"]
        before = rng.choice(held[not chinese] or [None]) if crossed else None
        yield Case(
            name,
            split,
            group,
            pattern,
            chinese,
            [own, *_others(mine, own, rng)],
            before,
            titles[chinese != bool(before)],
        )


def _others(records, own, rng):
    """Draw two records whose subjects differ from the own one."""
    held = {one["phrases"]["subject"]: one for one in records}
    held.pop(own["phrases"]["subject"])
    first, second = rng.sample(list(held.values()), 2)
    for one in rng.sample(list(held.values()), min(9, len(held))):
        # The first one also gives another publisher.
        if first["publisher"] != own["publisher"]:
            break
        first = one if one is not second else first
    return [first, second]


def plan(subjects, pool):
    """Return the planned turns. `subjects` are the records with phrases.

    Their order is random, so that each part of the list is a fair sample of
    all. A twin follows its original.
    """
    made = [
        _drawn(case)
        for split, count in wanted().items()
        for case in _cases(subjects, pool, split, count)
    ]
    random.Random(TURNS["draw"]["seed"]).shuffle(made)
    return [one for some in made for one in some]
