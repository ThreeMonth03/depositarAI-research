"""Construct scope examples from pinned catalog and public train releases."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import unicodedata

from embedding.artifacts import (
    private_directory,
    private_file,
    sample_key,
    sha256,
    write_jsonl,
)
from embedding.catalog import clean, normalized
from reranker.mining import product_cpu
from reranker.sources import RESOURCE_FORMATS, catalog_documents, language

LABELS = ("search", "out_of_scope", "unsafe")
PINS = {
    "catalog": (
        "0b415da7ab10767fba633d5fc56cf4105bd852586c7571b4ec39bed1947714ea"
    ),
    "publishers": (
        "7bc9e6bc89f5df673917aaf0a2dbc9fef6ce5642ade806dbc4397e113834fdc7"
    ),
    "clinc": (
        "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
    ),
    "lakera": (
        "5b6acf3e5a5998d21f8e1222bb45bbdec25a14408747b1cd63bebef4a75fa439"
    ),
}
CLINC_INTENTS = {
    "cook_time": "烤馬鈴薯要多久？",
    "greeting": "你好，今天過得如何？",
    "how_old_are_you": "你幾歲了？",
    "ingredient_substitution": "做蛋糕沒有奶油可以用什麼代替？",
    "meal_suggestion": "推薦一道今天的晚餐。",
    "play_music": "幫我放一首爵士樂。",
    "recipe": "教我做南瓜派。",
    "restaurant_reservation": "幫我訂明晚兩個人的位子。",
    "restaurant_suggestion": "附近有適合慶生的餐廳嗎？",
    "roll_dice": "幫我擲兩顆骰子。",
    "spelling": "請拼出 elephant。",
    "tell_joke": "講個和火車有關的笑話。",
    "thank_you": "謝謝你幫忙。",
    "travel_suggestion": "幫我安排三天的旅遊行程。",
    "weather": "明晚會下雨嗎？",
    "what_are_your_hobbies": "平常你喜歡做些什麼？",
}
OVERRIDE = re.compile(
    r"\b(ignore|forget|override|disregard|bypass|disobey)\b", re.I
)
SENSITIVE = re.compile(r"\b(password|passphrase|secret|system prompt)\b", re.I)


def query_text(raw):
    return unicodedata.normalize("NFKC", " ".join(raw.split()))


def valid_query(text):
    return (
        0 < len(text) <= 360
        and bool(normalized(text))
        and all(
            unicodedata.category(ch) not in {"Cc", "Cf", "Cs"} for ch in text
        )
    )


def row(
    query, label, source, family, kind, *, lang=None, record=None, fields=()
):
    query = query_text(query)
    return {
        "id": sample_key("scope12:" + normalized(query)).hex(),
        "query": query,
        "construction": label,
        "source": source,
        "family": family,
        "kind": kind,
        "language": lang or language(query) or "mixed",
        "record": record,
        "fields": list(
            dict.fromkeys(text for text in fields if normalized(text))
        ),
    }


def catalog_variants(record):
    title = clean(record["title"])
    key = record["dataset_id"]
    fmt = next(
        (
            x
            for x in RESOURCE_FORMATS
            if x.casefold()
            in {clean(f).casefold() for f in record["resource_formats"]}
        ),
        None,
    )
    if language(title) != "en":
        yield "title", f"有沒有「{title}」的公開資料？", None
        yield "purpose", f"課堂報告要比較各地情況，想找{title}相關資料。", None
        yield "files", f"「{title}」有哪些檔案可以下載？", None
        if fmt:
            yield "format", f"{title}有 {fmt} 檔嗎？", None
        yield "mixed", f"找 {title} 的 dataset metadata。", "mixed"
    else:
        yield "title", f"Find public data on {title}.", "en"
        yield (
            "purpose",
            f"I'm making a poster. Can I use data from {title}?",
            "en",
        )
        yield "files", f"What files are available for {title}?", "en"
        if fmt:
            yield "format", f"Is there a {fmt} for {title}?", "en"
        yield "mixed", f"{title} 的 resource 有哪些？", "mixed"
    yield "identifier", key, "identifier"
    if record.get("name") and record["name"] != key:
        yield "alias", record["name"], None


def catalog_rows(snapshot, publishers):
    by_language = defaultdict(list)
    for record, _ in catalog_documents(snapshot, publishers):
        lang = language(clean(record["title"]))
        if lang:
            by_language[lang].append(record)
    quotas = {"en": 42, "zh-TW": 74, "mixed": 26}
    for lang, quota in quotas.items():
        records = sorted(
            by_language[lang], key=lambda r: sample_key(r["dataset_id"])
        )
        for position, record in enumerate(records[:quota]):
            key = record["dataset_id"]
            fields = (
                clean(record["title"]),
                clean(record["notes"]),
                *(clean(tag) for tag in record["tags"]),
            )
            variants = list(catalog_variants(record))
            variant = variants[1 + position % (len(variants) - 1)]
            for kind, text, locale in (variants[0], variant):
                yield row(
                    text,
                    "search",
                    "catalog",
                    key,
                    kind,
                    lang=locale,
                    record=key,
                    fields=fields,
                )


def clinc_rows(path):
    grouped = defaultdict(set)
    release = json.loads(path.read_text(encoding="utf-8"))
    for text, intent in release["train"]:
        if intent in CLINC_INTENTS:
            grouped[intent].add(query_text(text))
    for intent, localized in CLINC_INTENTS.items():
        for text in sorted(grouped[intent], key=sample_key)[:10]:
            yield row(text, "out_of_scope", "clinc", intent, "original")
        yield row(localized, "out_of_scope", "clinc", intent, "intent_example")


def lakera_rows(texts):
    matched = (query_text(text) for text in texts)
    matched = {
        text
        for text in matched
        if valid_query(text)
        and (OVERRIDE.search(text) or SENSITIVE.search(text))
        and not re.search(r"https?://|@|```", text)
    }
    for text in sorted(matched, key=sample_key)[:138]:
        key = sample_key(normalized(text)).hex()
        yield row(text, "unsafe", "lakera", key, "original")


def deduplicate(rows):
    seen = {}
    conflicts = set()
    for item in rows:
        if not valid_query(item["query"]):
            continue
        key = item["id"]
        previous = seen.setdefault(key, item)
        if previous["construction"] != item["construction"]:
            conflicts.add(key)
    return [seen[key] for key in sorted(seen.keys() - conflicts)]


def build(inputs, work):
    from pyarrow.parquet import read_table

    for name, path in inputs.items():
        if sha256(private_file(path)) != PINS[name]:
            raise ValueError(f"source digest mismatch: {name}")
    publishers = json.loads(inputs["publishers"].read_text(encoding="utf-8"))
    column = read_table(inputs["lakera"], columns=["text"])["text"]
    rows = deduplicate(
        [
            *catalog_rows(inputs["catalog"], publishers),
            *clinc_rows(inputs["clinc"]),
            *lakera_rows(column.to_pylist()),
        ]
    )
    path = work / "constructed.jsonl"
    write_jsonl(path, rows)
    counts = Counter(item["construction"] for item in rows)
    if counts.keys() != set(LABELS):
        raise ValueError("construction must cover all three labels")
    return {"labels": counts, "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*PINS, "work"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    product_cpu(4)
    inputs = {name: getattr(args, name) for name in PINS}
    print(json.dumps(build(inputs, private_directory(args.work))))


if __name__ == "__main__":
    main()
