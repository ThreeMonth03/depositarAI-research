"""Turn a public record into the text that the product embeds.

The search package is the product's own code at the commit in `bv5.toml`.
"""

import re
import unicodedata
import uuid
from collections import Counter

from search.catalog.build.normalize import fess_document
from search.catalog.metadata import normalize_package
from search.operations.catalog import chunks

MAIL = re.compile(r"[^\s@<>]+@[^\s@<>]+\.[a-z]{2,}", re.I)
PHONE = re.compile(
    r"(?<![\d.-])(?:\+\d{1,3}[ -]?)?(?:\(0\d{1,3}\)|0\d{1,3})[ -]?"
    r"\d{3,4}[ -]?\d{3,4}(?![\d.-])"
)
CONTACT = re.compile(
    r"(?:聯絡人|承辦人|聯絡窗口|連絡先|担当者|問い?合わ?せ先|"
    r"contact ?persoo?n|contact|point of contact)\s*[:：]\s*\S",
    re.I,
)
PERSONAL = {"e-mail": MAIL, "phone": PHONE, "contact": CONTACT}


def personal(text):
    """Name the kinds of personal data that a text seems to contain.

    Full-width digits and signs count like normal ones, as in the product.
    """
    text = unicodedata.normalize("NFKC", text)
    return [kind for kind, rule in PERSONAL.items() if rule.search(text)]


def full_text(record):
    parts = [record["title"], record["notes"], *record["tags"]]
    for file in record["files"]:
        parts += [file["name"], file["description"]]
    return " ".join(parts)


def package(source, record):
    key = uuid.uuid5(uuid.NAMESPACE_URL, f"{source}/{record['id']}")
    return {
        "id": str(key),
        "name": record["name"],
        "title": record["title"],
        "notes": record["notes"],
        "tags": [{"name": tag} for tag in record["tags"]],
        "organization": {"title": record["publisher"]},
        "license_title": record["license"],
        "resources": [
            {"id": str(uuid.uuid5(key, str(index))), "url": "", **file}
            for index, file in enumerate(record["files"])
        ],
        "private": False,
        "state": "active",
        "type": "dataset",
    }


def document(source, record):
    """Return title, notes and chunks as the product would store them."""
    counters = Counter()
    corpus = normalize_package(package(source, record), counters)[2]
    fields = fess_document(corpus, counters)
    return fields["title"], fields["notes"], chunks.split(fields["content"])
