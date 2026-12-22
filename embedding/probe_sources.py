"""Read public split annotations and only the passages the probe needs."""

import csv
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from zipfile import ZipFile

from embedding.artifacts import jsonl, private_file, sample_key
from embedding.catalog import clean, normalized
from embedding.retrieval import (
    answer_key,
    archive_lines,
    miracl_judgments,
    miracl_passages,
    passage,
    span_articles,
    train_qrels,
)

DOC_ID = re.compile(rb'"_id"\s*:\s*"([^"\\]+)"')


@dataclass(frozen=True)
class Query:
    key: str
    text: str
    positives: frozenset[str]
    answers: frozenset[str] = frozenset()


def seeded_key(seed, *values):
    return sample_key("\0".join([str(seed), *values]))


def sample(queries, seed, limit, exclude=()):
    seen = set(exclude)
    result = []
    for query in sorted(queries, key=lambda q: seeded_key(seed, q.key)):
        text = normalized(query.text)
        if text and text not in seen and query.positives:
            result.append(query)
            seen.add(text)
        if len(result) == limit:
            break
    return result


def beir_member(archive, *parts):
    (member,) = [
        name
        for name in archive.namelist()
        if PurePosixPath(name).parts[-len(parts) :] == parts
    ]
    return member


def beir_queries(archive, split, namespace):
    positives = train_qrels(archive, beir_member(archive, "qrels", split))
    for row in archive_lines(archive, beir_member(archive, "queries.jsonl")):
        if gold := positives.get(row["_id"]):
            yield Query(
                row["_id"],
                clean(row["text"]),
                frozenset(namespace + key for key in gold),
            )


def beir_documents(archive, needed, namespace):
    import json

    remaining = {key.removeprefix(namespace) for key in needed}
    documents = {}
    with archive.open(beir_member(archive, "corpus.jsonl")) as stream:
        for line in stream:
            # Decode only requested records from the multi-million-row corpora.
            match = DOC_ID.search(line)
            key = match[1].decode() if match else json.loads(line)["_id"]
            if key in remaining:
                record = json.loads(line)
                doc_id = namespace + key
                documents[doc_id] = passage(
                    doc_id, record["title"], record["text"]
                )
                remaining.remove(key)
                if not remaining:
                    break
    return documents


def beir_data(paths, split, seed, limit):
    separate = len(paths) == 2
    with ZipFile(paths[0]) as train, ZipFile(paths[-1]) as heldout:
        train_ids, held_ids = ("train/", "heldout/") if separate else ("", "")
        train_rows = list(beir_queries(train, "train.tsv", train_ids))
        held_rows = list(beir_queries(heldout, f"{split}.tsv", held_ids))
        chosen = sample_splits(train_rows, held_rows, seed, limit)
        train_gold, held_gold = map(gold_ids, chosen)
        if separate:
            docs = beir_documents(train, train_gold, train_ids)
            docs.update(beir_documents(heldout, held_gold, held_ids))
        else:
            docs = beir_documents(train, train_gold | held_gold, "")
    return chosen, docs


def span_data(paths, source, seed, limit):
    lang = "zh-Hant" if source == "drcd" else "en"
    docs = {}
    splits = []
    for split, path in zip(("train", "dev"), paths, strict=True):
        queries = []
        for doc, rows in span_articles(path, source):
            key = f"{split}/{doc['id']}"
            docs[key] = dict(doc, id=key)
            for row in rows:
                answers = frozenset(
                    answer_key(answer["text"], lang)
                    for answer in row["answers"]
                ) - {""}
                if answers:
                    queries.append(
                        Query(
                            row["id"],
                            clean(row["question"]),
                            frozenset({key}),
                            answers,
                        )
                    )
        splits.append(queries)
    train, heldout = splits
    return sample_splits(train, heldout, seed, limit), docs


def miracl_topics(topics, qrels, convert):
    judgments = miracl_judgments(qrels)
    with topics.open(encoding="utf-8") as stream:
        for key, text in csv.reader(
            stream, delimiter="\t", quoting=csv.QUOTE_NONE
        ):
            if key in judgments and (gold := judgments[key][1]):
                yield Query(key, convert(clean(text)), frozenset(gold))


def gold_ids(rows):
    return set().union(*(row.positives for row in rows))


def sample_splits(train, heldout, seed, limit):
    return (
        sample(train, seed, limit, (normalized(q.text) for q in heldout)),
        sample(heldout, seed, limit),
    )


def miracl_data(paths, lang, seed, limit):
    if lang == "zh":
        from opencc import OpenCC

        convert = OpenCC("s2twp").convert
    else:
        convert = str
    train_topic, train_qrel, train_cache, dev_topic, dev_qrel, dev_cache = (
        paths
    )
    queries = sample_splits(
        list(miracl_topics(train_topic, train_qrel, convert)),
        list(miracl_topics(dev_topic, dev_qrel, convert)),
        seed,
        limit,
    )
    needed = gold_ids(queries[0] + queries[1])
    docs = miracl_passages(train_cache, needed)
    for row in jsonl(dev_cache):
        key = str(row["docid"])
        if key in needed:
            docs.setdefault(
                key, passage(key, row["title"], row["text"], key.split("#")[0])
            )
    return queries, {
        key: dict(
            doc,
            text=convert(doc["text"]),
            title=convert(doc["title"]),
            family=key.split("#")[0],
        )
        for key, doc in docs.items()
    }


def inputs_for(work, config):
    sources = {"arm_r": work["arm_r"], "public": work["public"]}
    return [
        private_file(sources[kind] / name)
        for kind, name in (entry.split("/", 1) for entry in config["files"])
    ]
