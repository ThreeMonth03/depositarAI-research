"""Find turns that are too close to questions that must stay unseen.

Whoever keeps the questions runs this, and shows nobody but the program the
file. It prints names of turns and how close they are, never a text, since a
turn can be the same as a question:
python -m reader.turns.near TURNS QUESTIONS > close.json

Of each turn, it compares the message and the subjects.
"""

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from reader.turns.files import mark

CLOSE = 0.5  # shared parts of the shorter text
SAME_SUBJECT = 0.8
LEAST = 4  # parts of a text that says enough to compare
FILLER = re.compile(
    r"\b(?:a|an|the|of|in|for|from|and|or|to|on|i|me|my|we|you|is|are|any|"
    r"some|have|has|do|does|can|could|please|want|need|show|find|give|look|"
    r"looking|data|dataset|datasets|about|with|that|there|what|which)\b|"
    r"資料集?|請問?|我想?要?|有沒有|找|看|幫|想|的|了|嗎|呢|吧"
)


def parts(text):
    """Return the words and pairs of characters that carry the meaning."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("臺", "台")
    text = FILLER.sub(" ", text)
    found = set(re.findall(r"[a-z]{2,}|\d+", text))
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        found |= {run[i : i + 2] for i in range(len(run) - 1)} or {run}
    return found


def texts(value):
    """Return every text of a JSON value, or of its lines."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, list):
        return []
    return [text for one in value for text in texts(one)]


def questions(path):
    """Read questions from JSON, from JSON lines or from plain lines."""
    text = path.read_text(encoding="utf-8")
    try:
        return texts(json.loads(text))
    except ValueError:
        pass
    lines = [line for line in text.splitlines() if line.strip()]
    try:
        return texts([json.loads(line) for line in lines])
    except ValueError:
        return lines


def _plain(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


class Unseen:
    """The questions, by the parts of their texts."""

    def __init__(self, held):
        held = list(held)
        self.same = set(map(_plain, held))
        self.held = [found for one in held if (found := parts(one))]
        self.places = defaultdict(set)
        for number, found in enumerate(self.held):
            for part in found:
                self.places[part].add(number)

    def closest(self, text):
        """Return the largest share of parts that a question has, too."""
        if _plain(text) in self.same:
            return 1.0
        mine = parts(text)
        near = set().union(*(self.places.get(part, ()) for part in mine))
        return max((self._share(mine, self.held[n]) for n in near), default=0)

    def about(self, subject):
        """Return the largest share of a subject that is in one question."""
        mine = parts(subject)
        near = set().union(*(self.places.get(part, ()) for part in mine))
        both = [len(mine & self.held[number]) for number in near]
        return max(both, default=0) / max(len(mine), 1)

    @staticmethod
    def _share(mine, other):
        """Compare with the shorter text.

        Two short texts have to be the same: many people write "as CSV".
        """
        least = min(len(mine), len(other))
        if least < LEAST:
            return float(mine == other)
        return len(mine & other) / least


def close_turns(rows, held):
    """Return the turns to leave out, with a mark of the message each."""
    unseen, found = Unseen(held), {}
    for row in rows:
        message = unseen.closest(row["message"])
        subject = max(map(unseen.about, row["subjects"]), default=0)
        if message >= CLOSE or subject >= SAME_SUBJECT:
            share = round(max(message, subject), 2)
            found[row["name"]] = {
                "message": mark(row["message"]),
                "close": share,
            }
    return found


def main(arguments):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("turns", type=Path)
    parser.add_argument("questions", type=Path, nargs="+")
    given = parser.parse_args(arguments)
    with given.turns.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    found = close_turns(
        rows, [text for path in given.questions for text in questions(path)]
    )
    json.dump(found, sys.stdout, indent=1)
    print(f"{len(found)} of {len(rows)} turns are too close", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
