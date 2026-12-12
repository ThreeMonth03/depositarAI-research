"""Build reranker query groups from allowed public metadata and train files."""

import re
from collections import Counter, defaultdict

from embedding.artifacts import (
    jsonl,
    private_file,
    sample_key,
    settings,
    sha256,
)
from embedding.build import FILES
from embedding.catalog import clean, normalized
from embedding.retrieval import span_articles
from embedding.sources import (
    drcd,
    licensed_usa,
    load,
    portal,
    row,
    usa,
    valid,
    wikidata_labels,
)
from embedding.sources import taiwan as taiwan_rows
from embedding.arm_r import configurations

TRAIN_SHA256 = {
    "drcd": "5e6268091ab98f0bb858f03c77fba85e23b31e49a91638e4f22d0d8ec703f79a",
    "squad": (
        "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"
    ),
}
SOURCES = ("taiwan", "usa", "wikidata", "drcd", "squad")
HAN = re.compile(r"[\u3400-\u9fff]")
LATIN = re.compile(r"[A-Za-z]{2,}")
YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
CC0 = "CC0-1.0"
OGL = "Taiwan OGL 1.0"
FEDERAL = "US federal public domain"
LICENCES = {
    "taiwan": {OGL},
    "usa": {CC0, FEDERAL},
    "wikidata": {CC0},
    "drcd": {"CC-BY-SA-3.0"},
    "squad": {"CC-BY-SA-4.0"},
}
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


def record(item, source, licence, credit):
    doc = item["document"]
    doc.update(
        id=f"{source}/{doc['id']}",
        entity=f"{source}/{doc['entity']}",
        source=source,
        licence=licence,
        attribution=doc["attribution"] or credit,
    )
    item.update(
        source=source,
        language={"zh-Hant": "zh-TW"}.get(item["language"], item["language"]),
        negatives=[],
    )
    return item


def usa_rows(paths):
    # The B-v4 adapter enforces explicit licence URLs and public access.
    claims = defaultdict(set)
    for path in paths:
        for entry in load(path)["results"]:
            url = (entry["dcat"] or {}).get("license")
            if entry["access_level"] == "public" and licensed_usa(url):
                licence = FEDERAL if "www.usa.gov/" in url else CC0
                claims[str(entry["identifier"])].add(licence)
    for item in usa(paths):
        licences = claims[item["document"]["id"]]
        if len(licences) == 1:
            yield item, next(iter(licences))


def wikidata_rows(paths):
    for key, labels in wikidata_labels(paths):
        if not re.fullmatch(r"Q[1-9]\d*", key):
            continue
        zh = labels.get("zh-tw") or labels.get("zh-hant") or ""
        en = labels.get("en", "")
        if language(zh) != "zh-TW" or language(en) != "en":
            continue
        if normalized(zh) == normalized(en):
            continue
        for lang, text in (
            ("zh-TW", f"{zh}的英文名稱是什麼？"),
            ("en", f"What is the Traditional Chinese label for {en}?"),
            ("mixed", f"{zh}（{en}）的中英文標籤"),
        ):
            yield row(lang, text, key, "", f"{zh} | {en}"), CC0


def squad_rows(path):
    for doc, questions in span_articles(path, "squad"):
        for question in questions:
            if any(
                a["text"] in doc["text"][:1400] for a in question["answers"]
            ):
                yield (
                    row(
                        "en",
                        question["question"],
                        doc["id"],
                        doc["title"],
                        doc["text"],
                        entity=doc["entity"],
                    ),
                    "CC-BY-SA-4.0",
                )


def adapters(source, paths):
    if source == "usa":
        return usa_rows(paths)
    if source == "wikidata":
        return wikidata_rows(paths)
    if source == "squad":
        return squad_rows(paths[0])
    make, licence = (
        (taiwan_rows, OGL) if source == "taiwan" else (drcd, "CC-BY-SA-3.0")
    )
    return ((item, licence) for item in make(paths))


def public_rows(inputs, b_v4, ledger):
    configs = {**settings()["sources"], "squad": configurations()["squad"]}
    for source in SOURCES:
        patterns = FILES.get(source, (configs["squad"]["file"],))
        paths = [
            private_file(path)
            for pattern in patterns
            for path in sorted(inputs.glob(pattern))
        ]
        if not paths:
            raise ValueError("missing approved upstream snapshot")
        spec = configs[source]
        hashes = {path.name: sha256(path) for path in paths}
        if source in b_v4 and (
            b_v4[source]["sha256"] != hashes
            or b_v4[source]["version"] != spec["version"]
            or b_v4[source]["license"] != spec["license"]
        ):
            raise ValueError("B-v4 source ledger mismatch")
        if source in TRAIN_SHA256 and list(hashes.values()) != [
            TRAIN_SHA256[source]
        ]:
            raise ValueError("upstream train release digest mismatch")
        ledger[source] = {
            "version": spec["version"],
            "url": spec["url"],
            "credit": spec["credit"],
            "licences": sorted(LICENCES[source]),
            "sha256": hashes,
        }
        yield from quota_examples(source, paths, spec)


def quota_examples(source, paths, spec):
    # The six approved snapshot paths contain far more QA and portal rows
    # than the initial mix can use. Keep enough headroom for screening.
    rows = defaultdict(dict)
    for item, licence in adapters(source, paths):
        if valid(item):
            group = record(item, source, licence, spec["credit"])
            rows[group["language"]].setdefault(
                normalized(group["query"]), group
            )
    quotas = {
        {"zh-Hant": "zh-TW"}.get(lang, lang): n
        for lang, n in spec["quota"].items()
    }
    if source == "wikidata":
        quotas["mixed"] = min(quotas["zh-TW"], quotas["en"])
    for lang, quota in sorted(quotas.items()):
        for key in sorted(rows[lang], key=sample_key)[:quota]:
            yield rows[lang][key]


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


def resource_keys(entry):
    urls = {
        (resource.get("url") or "").strip()
        for resource in entry.get("resources", ())
    }
    return sorted(
        sample_key(url).hex()
        for url in urls
        if url.startswith(("http://", "https://"))
    )


def catalog_groups(entry, licence):
    org = entry["organization"]["title"]
    resources = resource_keys(entry)
    for item in portal(
        language(entry["title"]),
        entry["dataset_id"],
        entry["title"],
        entry["notes"],
        org,
        tags=entry["tags"],
        formats=entry["resource_formats"],
    ):
        if not valid(item) or not (lang := language(item["query"])):
            continue
        item["language"] = lang
        doc = item["document"]
        years = sorted(set(YEAR.findall(doc["title"])))
        doc["years"] = years
        doc["tags"] = [clean(tag) for tag in entry["tags"] if clean(tag)]
        doc["aliases"] = [entry["name"]] if entry.get("name") else []
        doc["resource_keys"] = resources
        if item["query_kind"] == "title":
            item["required_year"] = years[0] if len(years) == 1 else None
        yield record(item, "catalog", licence, org)


def catalog_templates(entry, licence):
    """Add format-constrained retrieval and publisher lookup for one record."""
    original = next(
        (
            row
            for row in catalog_groups(entry, licence)
            if row["query_kind"] == "title"
        ),
        None,
    )
    if original is None:
        return
    doc = original["document"]
    title, publisher = doc["title"], doc["facets"]["publisher"]
    formats = {clean(fmt).casefold() for fmt in entry["resource_formats"]}
    preferred = next(
        (fmt for fmt in RESOURCE_FORMATS if fmt.casefold() in formats), ""
    )
    english = original["language"] == "en"
    if preferred:
        query = (
            f"Find {title} in {preferred} format"
            if english
            else f"找「{title}」的 {preferred} 檔案"
        )
        yield template(original, query, "resource_format")
    if publisher:
        query = (
            f"Who publishes {title}?"
            if english
            else f"「{title}」是哪個機關發布的？"
        )
        yield template(original, query, "publisher_lookup")


def template(original, query, kind):
    return {
        **original,
        "query": query,
        "language": language(query),
        "query_kind": kind,
    }
