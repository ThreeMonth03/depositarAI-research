"""What stands on the page: public titles, and a search in plain words."""

import re
import unicodedata
from collections import defaultdict

from reader.turns.settings import PLACES, TOWNS, TURNS

LONGEST = 80
BESIDE_HAN = re.compile("(?<=[\u4e00-\u9fff]) | (?=[\u4e00-\u9fff])")


def plain(text):
    """Return a text without case and full-width forms.

    A space beside a Chinese character means nothing, but one between two
    English words does: a hot dog isn't a hotdog.
    """
    text = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return BESIDE_HAN.sub("", text)


def same_text(left, right):
    """Say whether two subjects are the same words."""
    return plain(left) == plain(right)


def grams(text):
    """Return pairs of Chinese characters, and English words."""
    text = text.casefold()
    han = re.findall(r"[\u4e00-\u9fff]+", text)
    pairs = {run[i : i + 2] for run in han for i in range(len(run) - 1)}
    return pairs | set(re.findall(r"[a-z]{4,}", text))


class Titles:
    """The titles of one split and language, by their word parts."""

    def __init__(self, titles):
        self.titles = sorted({t for t in titles if 4 <= len(t) <= LONGEST})
        self.places = defaultdict(list)
        for number, title in enumerate(self.titles):
            for gram in grams(title):
                self.places[gram].append(number)

    def near(self, subject, rng):
        """Return the titles on the page, the most similar ones first."""
        score = defaultdict(float)
        for gram in sorted(grams(subject)):
            found = self.places.get(gram, ())
            for number in found:
                score[number] += 1 / len(found)
        best = sorted(score, key=lambda number: (-score[number], number))
        many = TURNS["draw"]["shown"]
        picked = [self.titles[number] for number in best[:many]]
        while len(picked) < min(many, len(self.titles)):
            title = rng.choice(self.titles)
            if title not in picked:
                picked.append(title)
        return picked


def _place_name(code):
    if code in TOWNS:
        return TOWNS[code]
    return PLACES[code][1] if code else None


def in_words(search):
    """Describe a search with the names that the second reader answers in."""
    time = search.get("time") or {}
    formats = search.get("formats") or {}
    office = search.get("publisher") or {}
    code = (search.get("place") or "").partition(":")[2]
    found = {
        "subject": search["topic"],
        "first": time.get("start"),
        "last": time.get("end"),
        "place": _place_name(code),
        "publisher": office.get("include"),
        "refused_publisher": office.get("exclude"),
        "language": "English" if "language" in search else None,
        "formats": formats.get("include"),
        "refused": formats.get("exclude"),
        "demands": [
            words
            for name, words in (
                ("licence", "free for commercial use"),
                ("file_access", "files to download"),
            )
            if name in search
        ],
    }
    return {name: value for name, value in found.items() if value}
