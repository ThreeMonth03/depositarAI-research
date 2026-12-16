"""Define shared scope labels and normalize and deduplicate first turns."""

import json
import re
import unicodedata
from collections import defaultdict

from embedding.artifacts import (
    sample_key,
)
from embedding.catalog import normalized
from reranker.sources import language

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
