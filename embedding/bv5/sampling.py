"""Draw at random from the hash of a name, so that every machine agrees."""

import hashlib
import re
from pathlib import Path

from embedding.catalog import normalized

# Records that a judge saw while the rules were still open. They stay out.
JUDGED = set(Path(__file__).with_name("judged.txt").read_text().splitlines())
# Records of the 200 questions of the failed blind check. They stay out, too.
CHECKED = set(Path(__file__).with_name("checked.txt").read_text().splitlines())
SEEN = JUDGED | CHECKED
SEED = "bv5-2026-12-22"
SCRIPT = {
    "zh": re.compile(r"[\u3400-\u9fff]"),
    "ja": re.compile(r"[\u3040-\u30ff]"),
    "en": re.compile(r"\b(?:the|of|and|in|for|from|with)\b", re.I),
    "nl": re.compile(r"\b(?:de|het|een|van|en|voor|met|zijn)\b", re.I),
}


def key(*parts):
    return hashlib.sha256("|".join((SEED, *parts)).encode()).digest()


def pick(options, *parts):
    return options[int.from_bytes(key(*parts)[:8], "big") % len(options)]


def in_language(text, language):
    """At least one function word or character for every 60 characters."""
    return len(SCRIPT[language].findall(text)) * 60 >= len(text)


def family(source, title):
    """Titles that differ only in digits, such as years, are one family."""
    return f"{source}/" + re.sub(r"\d+", "#", normalized(title))
