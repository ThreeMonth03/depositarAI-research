"""Extract the newest public datasets from an offline depositar bundle."""

import html
import re
import unicodedata
from datetime import datetime, timezone

MARKUP = re.compile(r"<[^<>]{1,200}>")
LINK = re.compile(r"(?i)(?:https?://|ftp://|mailto:|www\.)\S+")


def clean(value):
    text = LINK.sub(" ", MARKUP.sub(" ", html.unescape(value or "")))
    return " ".join(text.split())


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in text if char.isalnum())


def grams(text):
    return {text[i : i + 3] for i in range(max(1, len(text) - 2))}


def similar(left, right, threshold):
    common = len(left & right)
    return common >= threshold * (len(left) + len(right) - common)


def creation_date(row):
    value = datetime.fromisoformat(row["metadata_created"])
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def newest(rows, size):
    public = [
        row
        for row in rows
        if row["visibility"] == "public" and row["state"] == "active"
    ]
    ids = {row["dataset_id"] for row in public}
    if len(ids) != len(public) or not 0 < size < len(public):
        raise ValueError("invalid catalog identities or quarantine size")
    public.sort(key=lambda row: (creation_date(row), row["dataset_id"]))
    return [
        (row["dataset_id"], clean(row["title"]), clean(row["notes"]))
        for row in public[-size:]
    ]
