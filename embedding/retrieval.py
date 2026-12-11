"""Load annotated train pairs and find negatives within their own corpus."""

import csv
import io
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import PurePosixPath
from zipfile import ZipFile

from embedding.artifacts import jsonl, private_file, product_window, sample_key
from embedding.catalog import clean, normalized
from embedding.mine import BM25
from embedding.sources import row, valid

WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def passage(key, title, body, article=None):
    return {
        "id": str(key),
        "entity": str(article or clean(title) or key),
        "title": clean(title),
        "text": clean(body),
    }


def pair(lang, query, doc, excluded, negative, method):
    item = row(
        lang,
        query,
        doc["id"],
        doc["title"],
        doc["text"],
        entity=doc["entity"],
        excluded=excluded,
    )
    item["document"]["text"] = doc["text"]
    item.update(negatives=[negative], negative_method=method)
    return item


def miracl_files(inputs, lang):
    return tuple(
        private_file(inputs / name)
        for name in (
            f"topics.miracl-v1.0-{lang}-train.tsv",
            f"qrels.miracl-v1.0-{lang}-train.tsv",
            f"miracl-{lang}.jsonl.gz",
        )
    )


def miracl_passages(path, needed):
    docs = {}
    for record in jsonl(path):
        for field in ("positive_passages", "negative_passages"):
            for doc in record.get(field) or ():
                key = str(doc["docid"])
                if key in needed and key not in docs:
                    docs[key] = passage(key, doc["title"], doc["text"])
    return docs


def miracl_judgments(path):
    qrels = defaultdict(lambda: (set(), set()))
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            query_id, _, doc_id, score = line.split()
            qrels[query_id][{"0": 0, "1": 1}[score]].add(doc_id)
    return qrels


def miracl_pairs(paths, lang, convert):
    topics, judgments, corpus = paths
    qrels = miracl_judgments(judgments)
    ids = {
        key for groups in qrels.values() for group in groups for key in group
    }
    docs = miracl_passages(corpus, ids)
    if lang == "zh":
        docs = {
            key: dict(
                doc,
                title=convert(doc["title"]),
                text=convert(doc["text"]),
                entity=convert(doc["entity"]),
            )
            for key, doc in docs.items()
        }
    with topics.open(encoding="utf-8") as stream:
        for query_id, query in csv.reader(
            stream, delimiter="\t", quoting=csv.QUOTE_NONE
        ):
            negatives, positives = qrels[query_id]
            candidates = [
                docs[key]
                for key in sorted((negatives - positives) & docs.keys())
            ]
            blocked_text = {
                normalized(docs[key]["text"])
                for key in positives & docs.keys()
            }
            negative = next(
                (
                    doc
                    for doc in candidates
                    if normalized(doc["text"])
                    and normalized(doc["text"]) not in blocked_text
                ),
                None,
            )
            if negative is None:
                continue
            for key in sorted(positives & docs.keys(), key=sample_key):
                yield pair(
                    "zh-Hant" if lang == "zh" else lang,
                    convert(query) if lang == "zh" else query,
                    docs[key],
                    positives,
                    negative,
                    "human_qrel_0",
                )


def span_articles(path, source):
    data = json.loads(path.read_text(encoding="utf-8"))
    if source == "squad" and data["version"] != "1.1":
        raise ValueError("SQuAD v1.1 required")
    for article_index, article in enumerate(data["data"]):
        title = article["title"]
        for index, paragraph in enumerate(article["paragraphs"]):
            key = paragraph.get("id") or f"{article_index}:{index}"
            yield (
                passage(
                    key, title.replace("_", " "), paragraph["context"], title
                ),
                paragraph["qas"],
            )


def answer_key(text, lang):
    if lang == "zh-Hant":
        return normalized(text)
    words = WORDS.findall(text.casefold())
    return " " + " ".join(words) + " " if words else ""


def contains_answer(text, answers, lang):
    key = answer_key(text, lang)
    return any(answer in key for answer in answers)


def span_pairs(path, source, quota):
    lang = "zh-Hant" if source == "drcd" else "en"
    articles = list(span_articles(path, source))
    docs = [doc for doc, _ in articles]
    index = BM25([f"{doc['title']} {doc['text']}" for doc in docs])
    candidates = [
        (q["id"], q["question"], position, q["answers"])
        for position, (_, questions) in enumerate(articles)
        for q in questions
    ]

    def choices():
        for counter, (_, query, position, spans) in enumerate(
            sorted(candidates, key=lambda entry: sample_key(entry[0]))
        ):
            if counter % 25 == 0:
                product_window()
            doc = docs[position]
            answers = {answer_key(a["text"], lang) for a in spans} - {""}
            if not contains_answer(doc["text"][:1400], answers, lang):
                continue
            ranked = index.scores(query).most_common()
            negative = next(
                (
                    docs[i]
                    for i, _ in ranked
                    if docs[i]["entity"] != doc["entity"]
                    and not contains_answer(docs[i]["text"], answers, lang)
                ),
                None,
            )
            if negative is not None:
                yield pair(
                    lang,
                    query,
                    doc,
                    [doc["id"]],
                    negative,
                    "bm25",
                )

    return unique_pairs(choices(), quota)


def beir_members(archive):
    members = {
        PurePosixPath(name).name: name
        for name in archive.namelist()
        if PurePosixPath(name).name in {"corpus.jsonl", "queries.jsonl"}
    }
    (members["train.tsv"],) = [
        name
        for name in archive.namelist()
        if PurePosixPath(name).parts[-2:] == ("qrels", "train.tsv")
    ]
    return members


def archive_lines(archive, member):
    with archive.open(member) as stream:
        yield from map(json.loads, stream)


def train_qrels(archive, member):
    relevance = defaultdict(set)
    with archive.open(member) as stream:
        records = csv.DictReader(
            io.TextIOWrapper(stream, encoding="utf-8"), delimiter="\t"
        )
        for qrel in records:
            if int(qrel["score"]) > 0:
                relevance[qrel["query-id"]].add(qrel["corpus-id"])
    return relevance


def index_corpus(db, archive, member, relevant_ids):
    db.execute(
        "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, title, text)"
    )
    gold = {}
    for count, record in enumerate(archive_lines(archive, member)):
        if count % 10000 == 0:
            product_window()
        doc = passage(record["_id"], record["title"], record["text"])
        if doc["id"] in relevant_ids:
            gold[doc["id"]] = doc
        db.execute(
            "INSERT INTO docs VALUES (?, ?, ?)",
            (doc["id"], doc["title"], doc["text"]),
        )
    db.commit()
    db.execute(
        "CREATE VIRTUAL TABLE vocab USING fts5vocab(docs, 'row')"
    ).close()
    return gold


def search_terms(db, query):
    counts = []
    for word in sorted(set(WORDS.findall(query.casefold()))):
        result = db.execute(
            "SELECT doc FROM vocab WHERE term = ?", (word,)
        ).fetchone()
        if result and result[0] <= 50_000:
            counts.append((result[0], word))
    # Rare terms bound work against multi-million-passage corpora.
    return " OR ".join(f'"{word}"' for _, word in sorted(counts)[:6])


def beir_negative(db, query, blocked, gold):
    expression = search_terms(db, query)
    if not expression:
        return None
    titles = {normalized(doc["title"]) for doc in gold} - {""}
    texts = {normalized(doc["text"]) for doc in gold} | {""}
    candidates = db.execute(
        "SELECT id, title, text FROM docs WHERE docs MATCH ? "
        "ORDER BY rank LIMIT 128",
        (expression,),
    )
    for key, title, body in candidates:
        if (
            key not in blocked
            and normalized(title) not in titles
            and normalized(body) not in texts
        ):
            return passage(key, title, body)
    return None


def beir_candidates(db, queries, qrels, gold):
    for idx, (key, query) in enumerate(queries):
        if idx % 25 == 0:
            product_window()
        blocked = qrels[key]
        relevant = [
            gold[key] for key in sorted(blocked, key=sample_key) if key in gold
        ]
        if not relevant:
            continue
        negative = beir_negative(db, query, blocked, relevant)
        if negative is not None:
            yield pair("en", query, relevant[0], blocked, negative, "bm25")


def beir_pairs(path, quota):
    # SQLite unlinks the temporary index on close. Use local scratch for I/O.
    with ZipFile(path) as archive, closing(sqlite3.connect("")) as db:
        db.execute("PRAGMA temp_store=FILE")
        members = beir_members(archive)
        qrels = train_qrels(archive, members["train.tsv"])
        queries = sorted(
            (
                (entry["_id"], entry["text"])
                for entry in archive_lines(archive, members["queries.jsonl"])
                if entry["_id"] in qrels
            ),
            key=lambda entry: sample_key(entry[0]),
        )
        gold = index_corpus(
            db, archive, members["corpus.jsonl"], set().union(*qrels.values())
        )
        return unique_pairs(beir_candidates(db, queries, qrels, gold), quota)


def unique_pairs(rows, quota, *, extra_positives=False):
    """Prefer unique queries, then fill from other judged positives."""
    selected, extras = [], []
    seen_queries, seen_pairs = set(), set()
    for item in rows:
        if not valid(item):
            continue
        query = normalized(item["query"])
        key = query, normalized(item["document"]["text"])
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        if query in seen_queries:
            if extra_positives:
                extras.append(item)
            continue
        seen_queries.add(query)
        selected.append(item)
        if len(selected) == quota:
            return selected
    return (selected + extras)[:quota]
