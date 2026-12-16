"""Select licensed public catalog records and infer text language."""

import re
from collections import Counter

from embedding.artifacts import (
    jsonl,
    private_file,
)

HAN = re.compile(r"[\u3400-\u9fff]")
LATIN = re.compile(r"[A-Za-z]{2,}")
CC0 = "CC0-1.0"
OGL = "Taiwan OGL 1.0"
CATALOG_LICENCES = {
    ("twogd", "TWOGDL"): OGL,
    ("cc-zero", "CC0 1.0"): CC0,
    ("cc-by", "CC-BY 4.0"): "CC-BY-4.0",
    ("cc-by-sa", "CC-BY-SA 4.0"): "CC-BY-SA-4.0",
}
RESOURCE_FORMATS = (
    "CSV",
    "JSON",
    "GeoJSON",
    "XLSX",
    "XLS",
    "KML",
    "PDF",
    "ZIP",
)


def language(text):
    if HAN.search(text):
        return "mixed" if LATIN.search(text) else "zh-TW"
    return "en" if LATIN.search(text) else None


def catalog_documents(snapshot, approvals, *, counts=None):
    """Project licensed metadata whose publisher has a recorded approval."""
    if counts is None:
        counts = Counter()
    seen = set()
    for entry in jsonl(private_file(snapshot)):
        key = entry["dataset_id"]
        if key in seen:
            raise ValueError("duplicate catalog identity")
        seen.add(key)
        counts["snapshot_records"] += 1
        if entry["visibility"] != "public" or entry["state"] != "active":
            continue
        counts["public_active_records"] += 1
        org = entry["organization"]
        publisher = approvals.get(org["id"])
        licence = CATALOG_LICENCES.get(
            (entry["license_id"], entry["license_title"])
        )
        if not licence:
            continue
        counts["explicit_licence_records"] += 1
        if not publisher or publisher["name"] != org["name"]:
            continue
        if not publisher["evidence"] or not publisher["jurisdiction"]:
            raise ValueError("publisher approval requires evidence")
        if publisher["jurisdiction"].upper() in {"CN", "CHN", "PRC"}:
            continue
        counts["approved_publisher_records"] += 1
        yield entry, licence
