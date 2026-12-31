"""Read the settings of the turns that the model learns from.

The patterns and the wordings that a plan draws from aren't public. They are
in the file that TURNS_WORDINGS names, or in wordings.local.toml beside this
program. tests/turns_wordings.toml shows its form with a few lines of each.
"""

import os
import sys
import tomllib
from pathlib import Path

WORDINGS_FILE = Path(
    os.environ.get("TURNS_WORDINGS")
    or Path(__file__).with_name("wordings.local.toml")
)
TURNS = tomllib.loads(
    Path(__file__).with_name("turns.toml").read_text(encoding="utf-8")
)
# Programs that make a plan or a request need them. The others don't.
WORDINGS = (
    tomllib.loads(WORDINGS_FILE.read_text(encoding="utf-8"))
    if WORDINGS_FILE.is_file()
    else {}
)
FORMATS = TURNS["formats"]
PLACES = TURNS["places"]
TOWNS = TURNS["towns"]
ABOUT_ME = TURNS["about_me"]
PATTERNS = WORDINGS.get("patterns", {})
NAMES = WORDINGS.get("names", {})
NAMED = WORDINGS.get("named", {})
LIFE = WORDINGS.get("life", {})
QUESTIONS = WORDINGS.get("questions", {})
WAYS = WORDINGS.get("ways", {})
LATER = WORDINGS.get("later", {})
SPLITS = tuple(TURNS["turns"])


def wordings_needed():
    """Stop a program that can't do without the wordings."""
    if not WORDINGS:
        sys.exit(f"no patterns and wordings in {WORDINGS_FILE.name}")


def mine(wordings, split):
    """Return the wordings of one split: the last one is for the test."""
    if split == "test":
        return wordings[-1:]
    return wordings[-2:-1] if split == "choose" else wordings[:-2]


def share(whole, weights):
    """Split a whole number by weights, without losing any."""
    total = sum(weights.values())
    parts = {name: int(whole * w / total) for name, w in weights.items()}
    for name in sorted(parts, key=weights.get, reverse=True):
        if sum(parts.values()) == whole:
            break
        parts[name] += 1
    return parts
