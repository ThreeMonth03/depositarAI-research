"""Remove written questions that are unusable or copy the title."""

import re

from search.catalog.errors import UnsafeQuery
from search.catalog.query import normalize_query

from embedding.bv5.documents import personal
from embedding.bv5.sampling import SCRIPT
from embedding.catalog import grams, normalized

HAN = re.compile(r"[\u3400-\u9fff]")
KANA = SCRIPT["ja"]
# The person can't know the record, so a question can't talk about it.
RECORD = re.compile(
    r"\b(?:this|the) (?:dataset|record)\b|\bdo(?:es)? (?:this|these|it)\b|"
    r"\b(?:this|these) (?:data|files?|study|review|survey|report|table)\b|"
    r"(?:這|該|此)(?:個|份|筆|項)?(?:資料|數據|報告|檔案)|"
    r"資料[裡中內]面?(?:有|是否)|裡面(?:有|是否)|"
    r"この(?:データ|資料|統計|調査)|"
    r"\bdeze (?:dataset|data|gegevens)\b|\bbevat (?:dit|deze|het)\b",
    re.I,
)
COPIED = 0.5
BORROWED = 0.45
WHOLE = 0.9
# Characters that a Japanese or Taiwanese text has. Simplified Chinese fails.
CHARSET = {"ja": "cp932", "zh": "cp950"}


def foreign_characters(text, language):
    try:
        text.encode(CHARSET.get(language, "utf-8"))
    except UnicodeEncodeError:
        return True
    return False


def wrong_language(text, language, style):
    if language == "zh":
        return not HAN.search(text) or bool(KANA.search(text))
    if language == "ja":
        # Search words can be written without kana.
        found = HAN if style == "keywords" else KANA
        return not (found.search(text) or KANA.search(text))
    if HAN.search(text) or KANA.search(text):
        return True
    if style == "keywords":
        return False
    english, dutch = (len(SCRIPT[x].findall(text)) for x in ("en", "nl"))
    return dutch <= english if language == "nl" else dutch > english


def copied(title, text):
    """Return the share of the title that the question repeats.

    The second value is the share of the question that comes from the title.
    """
    wanted, found = grams(normalized(title)), grams(normalized(text))
    common = len(wanted & found)
    return common / len(wanted), common / len(found)


def copies(title, text):
    """A question may name the subject, but it has to add something."""
    title_share, own_share = copied(title, text)
    return len(normalized(title)) >= 8 and (
        title_share >= WHOLE
        or (title_share >= COPIED and own_share >= BORROWED)
    )


def reject(row, text):
    """Name the first rule that a question breaks."""
    if not text or "\n" in text:
        return "no single line"
    if personal(text):
        return "personal data"
    try:
        normalize_query(text)
    except UnsafeQuery:
        return "not accepted by the product"
    if foreign_characters(text, row["language"]) or wrong_language(
        text, row["language"], row["style"]
    ):
        return "wrong language"
    if RECORD.search(text):
        return "talks about the record"
    if copies(row["title"], text):
        return "copies the title"
    return None
