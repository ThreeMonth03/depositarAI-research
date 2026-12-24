"""Give the pairs their hard negatives, and count everything.

`dropped.txt` lists pairs and documents to leave out, without a reason: some
overlap with a question set, others are random. No other pair takes the place.
A rule that came after the ranking removes pairs, too, and others move up in
the quota. These have no ranking, so they are left out.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import chain, zip_longest
from pathlib import Path

from embedding.artifacts import jsonl, private_directory, sha256, write_jsonl
from embedding.bv5.fetch import CONFIG
from embedding.bv5.pairs import plain_query
from embedding.catalog import normalized

RULE = CONFIG["negatives"]
# Their texts come from Wikipedia, so they need a file under CC BY-SA.
WIKIPEDIA = ("drcd", "mkqa", "mrtydi", "names")


def left_out(pairs, pool, listed):
    """Return the IDs of all pairs and of all documents to leave out.

    A query or a text on the list is left out under every other ID, too.
    """
    queries = {
        normalized(pair["query"]) for pair in pairs if pair["id"] in listed
    }
    hits = [pair for pair in pairs if normalized(pair["query"]) in queries]
    docs = [*pool, *(pair["document"] for pair in pairs)]
    gone = listed | {pair["document"]["id"] for pair in hits}
    texts = {normalized(doc["text"]) for doc in docs if doc["id"] in gone}
    gone |= {doc["id"] for doc in docs if normalized(doc["text"]) in texts}
    dropped = {
        pair["id"]
        for pair in pairs
        if pair["document"]["id"] in gone
        or normalized(pair["query"]) in queries
    }
    return dropped, gone


def negatives(query, ranked, pool, limit, counts):
    """Split the candidates into trusted negatives and possible answers.

    Trusted ones alternate between BM25 and the base model. A candidate may be
    a real answer if it holds the whole query, or if its score isn't clearly
    below that of the right document.
    """
    trusted, answers = {"bm25": [], "dense": []}, []
    for found in ranked["candidates"]:
        doc = pool.get(found["key"])
        if doc is None:
            continue
        counts["candidates"] += 1
        if normalized(query) in normalized(f"{doc['title']} {doc['text']}"):
            counts["hold the query"] += 1
            answers.append(doc["id"])
            continue
        if found["score"] - ranked["positive"] > limit:
            counts["removed by the reranker"] += 1
            answers.append(doc["id"])
            continue
        for name, rows in trusted.items():
            if found[name]:
                rows.append(doc)
    chosen = {}
    for doc in chain.from_iterable(
        zip_longest(trusted["dense"], trusted["bm25"])
    ):
        if doc and doc["id"] not in answers:
            chosen.setdefault(doc["family"], doc)
    fields = ("id", "family", "title", "text")
    rows = [
        {name: doc[name] for name in fields}
        for doc in list(chosen.values())[: RULE["keep"]]
    ]
    return rows, answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = private_directory(args.root)
    records = {
        f"{row['source']}/{row['id']}": row
        for row in jsonl(root / "candidates.jsonl")
    }
    ranked = {row["id"]: row for row in jsonl(root / "ranked.jsonl")}
    pairs = list(jsonl(root / "pairs.jsonl"))
    docs = list(jsonl(root / "pool.jsonl"))
    listed = set((root / "dropped.txt").read_text().split())
    dropped, gone = left_out(pairs, docs, listed)
    pools = defaultdict(dict)
    for doc in docs:
        if doc["id"] not in gone:
            pools[doc["pool"]][doc["key"]] = doc
    ours, people, counts = [], [], defaultdict(Counter)
    for pair in pairs:
        if pair["id"] in dropped or pair["id"] not in ranked:
            continue
        found = counts[f"{pair['source']} {pair['language']}"]
        # People graded the documents of an NTCIR topic as wrong. Their grade
        # counts more than the score of a model.
        graded = pair["pool"].startswith(f"{pair['source']}/")
        limit = math.inf if graded else RULE["limit"]
        rows, answers = negatives(
            pair["query"],
            ranked[pair["id"]],
            pools[pair["pool"]],
            limit,
            found,
        )
        item = {
            name: pair[name]
            for name in ("id", "source", "language", "query", "document")
        }
        item["negatives"] = rows
        item["known"] = sorted({*pair["known"], *answers} - gone)
        ours.append(item)
        if pair["pool"] == pair["source"]:
            record = records[pair["document"]["id"]]
            found[f"asks with {plain_query(record)[0]}"] += 1
            found["later chunk"] += record["chunk"] > 0
        else:
            people.append(item)
        found["pairs"] += 1
        found[f"{len(rows)} negatives"] += 1
    write_jsonl(root / "ours.jsonl", ours)
    write_jsonl(root / "people.jsonl", people)
    for name, wanted in (("wikipedia", True), ("portals", False)):
        rows = [row for row in ours if (row["source"] in WIKIPEDIA) is wanted]
        write_jsonl(root / f"ours-{name}.jsonl", rows)
    families = Counter(row["document"]["family"] for row in ours)
    report = {
        "pairs": len(ours),
        "largest family": families.most_common(1)[0][1],
        "total": dict(sum(counts.values(), Counter())),
        "ours": sha256(root / "ours.jsonl"),
        "people": sha256(root / "people.jsonl"),
        "sources": {name: dict(row) for name, row in sorted(counts.items())},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
