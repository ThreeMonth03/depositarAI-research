"""Take question and document pairs that people wrote or graded."""

import json
import re

from opencc import OpenCC
from search.catalog.metadata import MetadataError
from search.operations.catalog import chunks

from embedding.artifacts import jsonl
from embedding.bv5 import documents, sources
from embedding.bv5.fetch import CONFIG, pinned
from embedding.bv5.sampling import SEEN, family, key, pick
from embedding.catalog import clean, normalized

# These words point at a paragraph that a reader of the question can't see.
POINTER = re.compile(
    r"[該此這那他她它其]|上述|文中|本文|[前後]者|[これその]の|"
    r"\b(?:he|she|it|this|these|they|his|her)\b",
    re.I,
)
# A bracket with a foreign name, such as "（英語：Nantun District）".
FOREIGN = re.compile(r"[（(](?=[^（()）]*[A-Za-zぁ-ヿ])[^（()）]*[)）]")
LIMIT = CONFIG["human"]
NTCIR = {"datagov": ("en", "e"), "estat": ("ja", "j")}


def pair(source, language, query, doc, pool, known=()):
    """Return a pair. `pool` names the documents to search for negatives."""
    return {
        "source": source,
        "language": language,
        "query": clean(query),
        "document": doc,
        "known": sorted({doc["id"], *known}),
        "pool": pool,
    }


def article(source, language, identity, title, text):
    """All passages of one Wikipedia article are one family."""
    return {
        "id": f"{source}/{identity}",
        "family": f"wikipedia/{language}/{normalized(title)}",
        "title": title,
        "text": text,
    }


def first_chunk(source, record):
    """Return the first chunk of a record, or None if the product refuses."""
    try:
        title, _, parts = documents.document(source, record)
    except MetadataError:
        return None
    return {
        "id": f"{source}/{record['id']}",
        "family": family(source, record["title"]),
        "title": title,
        "text": parts[0],
    }


def first_of_each(rows, size):
    """Take one row for each document, in the order of the seeded hash."""
    chosen = {}
    for row in sorted(
        rows, key=lambda row: key("human", row["document"]["id"], row["query"])
    ):
        chosen.setdefault(row["document"]["id"], row)
    return sorted(
        chosen.values(), key=lambda row: key("human", row["document"]["id"])
    )[:size]


def answer_chunk(context, start):
    """Return the chunk of the product in which the answer begins."""
    for chunk in chunks.split(context):
        if start < len(chunk):
            return chunk
        start -= len(chunk)
    raise ValueError("the answer is outside the paragraph")


def drcd(root):
    """Delta Reading Comprehension Dataset, Traditional Chinese."""
    convert = OpenCC("s2tw").convert
    path = pinned(root, "drcd.json")
    for entry in json.loads(path.read_bytes())["data"]:
        for paragraph in entry["paragraphs"]:
            for item in paragraph["qas"]:
                if not POINTER.search(item["question"]):
                    start = item["answers"][0]["answer_start"]
                    doc = article(
                        "drcd",
                        "zh",
                        entry["id"],
                        convert(entry["title"]),
                        answer_chunk(paragraph["context"], start),
                    )
                    yield pair(
                        "drcd", "zh", item["question"], doc, "wikipedia/zh"
                    )


def mrtydi(root, language):
    for row in jsonl(pinned(root, f"mrtydi-{language}.jsonl.gz")):
        for passage in row["positive_passages"]:
            text = clean(passage["text"])
            if len(text) >= 80 and not POINTER.search(row["query"]):
                doc = article(
                    "mrtydi",
                    language,
                    f"{language}/{passage['docid'].split('#')[0]}",
                    clean(passage["title"]),
                    chunks.split(text)[0],
                )
                yield pair(
                    "mrtydi",
                    language,
                    row["query"],
                    doc,
                    f"wikipedia/{language}",
                )


def mkqa(root):
    """Questions in three languages about English articles."""
    for row in jsonl(root / "mkqa.jsonl.gz"):
        language = pick(("zh", "zh", "ja", "ja", "nl"), "mkqa", row["id"])
        text = chunks.split(clean(row["text"]))[0]
        doc = article("mkqa", "en", row["id"], clean(row["title"]), text)
        yield pair("mkqa", language, row[language], doc, "wikipedia/en")


def names(root):
    """English and Japanese names of Chinese articles.

    The first sentence of a lead gives foreign names in brackets. They are
    removed, or the pair would only teach to match strings. A name that is
    still in the lead is kept for at most one pair in five.
    """
    convert = OpenCC("jp2t").convert
    hidden, visible = [], []
    for row in jsonl(root / "names.jsonl.gz"):
        first, stop, rest = clean(row["text"]).partition("。")
        text = FOREIGN.sub("", first) + stop + rest
        if len(text) < 80:
            continue
        both = ("en", "en", "en", "ja", "ja")
        options = [name for name in both if row[name]]
        language = pick(options, "names", row["id"])
        query = " ".join(re.split(r"\s*[()（）]\s*", row[language])).strip()
        doc = article(
            "names",
            "zh",
            row["id"],
            clean(row["title"]),
            chunks.split(text)[0],
        )
        # "苓雅区" and "苓雅區" differ only in the form of a character.
        name = normalized(convert(query))
        found = name in normalized(doc["title"] + doc["text"])
        (visible if found else hidden).append(
            pair("names", language, query, doc, "wikipedia/zh")
        )
    size = min(LIMIT["names"], len(hidden) * 5 // 4)
    hidden = first_of_each(hidden, size)
    return hidden + first_of_each(visible, min(size // 5, size - len(hidden)))


def ntcir(root, source, blocked):
    """Return pairs of grade L2 and the documents of grade L0.

    A record is left out if it is relevant to a test topic (`blocked`), and a
    document of grade L0 if it is of the same family as a relevant one.
    """
    language, code = NTCIR[source]
    topics = sources.topics(root, code, "train")
    wanted = {name for rows in topics.values() for name, _ in rows}
    path = pinned(root, f"ntcir-{code}.jsonl.bz2")
    if source == "datagov":
        rows = sources.datagov(path, licensed=False)
        found = [row for row in rows if row["id"] in wanted]
    else:
        found = list(sources.estat(path, wanted))
    families = {row["id"]: family(source, row["title"]) for row in found}
    docs = {
        row["id"]: first_chunk(source, row)
        for row in found
        if row["license"]
        and f"{source}/{row['id']}" not in SEEN
        and not blocked(row)
        and not documents.personal(documents.full_text(row))
    }
    pairs, negatives = [], []
    for query, graded in topics.items():
        pool = f"{source}/{query}"
        relevant = [name for name, grade in graded if grade > 0]
        known = {f"{source}/{name}" for name in relevant} - SEEN
        near = {families.get(name) for name in relevant}
        graded.sort(key=lambda row: key("ntcir", query, row[0]))
        usable = [
            (doc, grade) for name, grade in graded if (doc := docs.get(name))
        ]
        best = [doc for doc, grade in usable if grade == 2]
        pairs += [
            pair(source, language, query, doc, pool, known)
            for doc in best[: LIMIT["ntcir"]]
        ]
        negatives += [
            {**doc, "pool": pool}
            for doc, grade in usable
            if grade == 0 and doc["family"] not in near
        ]
    return pairs, negatives
