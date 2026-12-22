"""Join written and human questions with their documents.

`pairs.jsonl` holds one question with one document that answers it.
`pool.jsonl` holds the documents in which hard negatives are searched. A pair
and its negatives come from the same pool, so they have the same language.
"""

import argparse
import hashlib
from collections import Counter
from itertools import chain
from pathlib import Path

from search.catalog.errors import UnsafeQuery
from search.catalog.query import normalize_query

from embedding.artifacts import jsonl, private_directory, write_jsonl
from embedding.bv5 import documents, human
from embedding.bv5.candidates import excluded
from embedding.bv5.fetch import CONFIG
from embedding.bv5.questions import reject
from embedding.bv5.sampling import family
from embedding.catalog import normalized


def written(candidates, answers, counts):
    """Yield a pair for each question that passed all checks."""
    for row, answer in zip(candidates, answers, strict=True):
        if (row["source"], row["id"]) != (answer["source"], answer["id"]):
            raise ValueError("the questions belong to other records")
        last = answer["tries"][0]
        if last["reason"] is None and reject(row, last["text"]) is None:
            doc = chunk(row, row["text"])
            yield human.pair(
                row["source"],
                row["language"],
                last["text"],
                doc,
                row["source"],
            )
        else:
            counts[row["source"], "no question passed"] += 1


def chunk(row, text):
    return {
        "id": f"{row['source']}/{row['id']}",
        "family": family(row["source"], row["title"]),
        "title": row["title"],
        "text": text,
    }


def cleaned(pairs, counts):
    """Apply the rules that hold for all sources; drop what repeats."""
    queries, texts = {}, {}
    for pair in pairs:
        source, doc = pair["source"], pair["document"]
        try:
            query = normalize_query(pair["query"])
        except UnsafeQuery:
            query = None
        text = normalized(doc["text"])
        # The ID of an e-Stat table looks like a phone number.
        shown = doc["text"].replace(doc["id"].split("/", 1)[-1], "")
        if query is None:
            reason = "not accepted by the product"
        elif documents.personal(f"{query} {doc['title']} {shown}"):
            reason = "personal data"
        elif (
            queries.setdefault(normalized(query), pair["pool"])
            != (pair["pool"])
            or texts.setdefault(text, doc["id"]) != doc["id"]
        ):
            reason = "repeated"
        else:
            reason = "kept"
            name = f"{source}|{doc['id']}|{query}"
            digest = hashlib.sha256(name.encode()).hexdigest()[:12]
            yield {**pair, "id": f"{source}-{digest}", "query": query}
        counts[source, reason] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("catalog", type=Path, help="public catalog, JSONL")
    args = parser.parse_args()
    root = private_directory(args.root)
    limit, counts = CONFIG["human"], Counter()
    titles = [row["title"] for row in jsonl(args.catalog)]
    records, near = excluded(root, titles)

    def blocked(record):
        return record["id"] in records or record["title"] in near

    candidates = list(jsonl(root / "candidates.jsonl"))
    graded, pool = [], []
    for source in human.NTCIR:
        found, negatives = human.ntcir(root, source, blocked)
        graded += found
        pool += negatives
    people = [
        *human.names(root),
        *human.first_of_each(human.mkqa(root), limit["mkqa"]),
        *human.first_of_each(human.drcd(root), limit["drcd"]),
        *human.first_of_each(human.mrtydi(root, "en"), limit["mrtydi"]),
        *human.first_of_each(human.mrtydi(root, "ja"), limit["mrtydi"]),
    ]
    answers = jsonl(root / "written.jsonl")
    pairs = chain(graded, people, written(candidates, answers, counts))
    rows = list(cleaned(pairs, counts))
    write_jsonl(root / "pairs.jsonl", rows)
    # Only documents that are in a pair, so that each went through all screens.
    used = {pair["document"]["id"] for pair in rows}
    pool += [
        {**chunk(row, text), "pool": row["source"]}
        for row in candidates
        if f"{row['source']}/{row['id']}" in used
        for text in row["chunks"]
    ]
    pool += [
        {**pair["document"], "pool": pair["pool"]}
        for pair in rows
        if pair["pool"].startswith("wikipedia/")
    ]
    write_jsonl(
        root / "pool.jsonl",
        [{**doc, "key": index} for index, doc in enumerate(pool)],
    )
    for (source, reason), count in sorted(counts.items()):
        print(source, reason, count)


if __name__ == "__main__":
    main()
