"""Join queries with the documents that answer them.

Portal records get their own title or tags as the query. The questions that a
model had written for them failed the blind check (see the data card).

`pairs.jsonl` holds one question with one document that answers it.
`pool.jsonl` holds the documents in which hard negatives are searched. A pair
and its negatives come from the same pool, so they have the same language.
"""

import argparse
import hashlib
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

from search.catalog.errors import UnsafeQuery
from search.catalog.query import normalize_query

from embedding.artifacts import jsonl, private_directory, write_jsonl
from embedding.bv5 import documents, human
from embedding.bv5.candidates import excluded
from embedding.bv5.fetch import CONFIG
from embedding.bv5.sampling import SEEN, family, key, pick
from embedding.catalog import clean, normalized

QUOTA = CONFIG["quota"]


def plain_query(record):
    """Return what a record asks with, and the query.

    It is the title, or for half of the records with tags, the tags.
    """
    tags = list(dict.fromkeys(clean(tag) for tag in record["tags"]))
    if len(tags) >= 2 and pick((True, False), "plain", record["id"]):
        return "tags", " ".join(tags[:5])
    return "title", record["title"]


def titled(candidates):
    """Yield a pair for each portal record."""
    for row in candidates:
        yield human.pair(
            row["source"],
            row["language"],
            plain_query(row)[1],
            chunk(row, row["text"]),
            row["source"],
        )


def chunk(row, text):
    return {
        "id": f"{row['source']}/{row['id']}",
        "family": family(row["source"], row["title"]),
        "title": row["title"],
        "text": text,
    }


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def cleaned(pairs, near, counts):
    """Apply the rules that hold for all sources; drop what repeats.

    `near` holds the titles and test topics that no text may be close to.
    """
    queries, texts = {}, {}
    for pair in pairs:
        source, doc = pair["source"], pair["document"]
        try:
            query = normalize_query(pair["query"])
        except UnsafeQuery:
            query = None
        text = normalized(doc["text"])
        # Only a graded topic can have several documents.
        graded = pair["pool"].startswith(f"{source}/")
        owner = pair["pool"] if graded else doc["id"]
        # The ID of an e-Stat table looks like a phone number.
        shown = doc["text"].replace(doc["id"].split("/", 1)[-1], "")
        if doc["id"] in SEEN:
            reason = "seen by a judge"
        elif query is None:
            reason = "not accepted by the product"
        elif documents.personal(f"{query} {doc['title']} {shown}"):
            reason = "personal data"
        elif any(part in near for part in (query, doc["title"], doc["text"])):
            reason = "excluded title"
        elif (
            queries.setdefault(normalized(query), owner) != owner
            or texts.setdefault(text, doc["id"]) != doc["id"]
        ):
            reason = "repeated"
        else:
            reason = "kept"
            name = digest(f"{source}|{doc['id']}|{query}")
            yield {**pair, "id": f"{source}-{name}", "query": query}
        counts[source, reason] += 1


def selected(pairs):
    """Take the wanted number of portal records, in the seeded order."""
    groups = defaultdict(list)
    for pair in sorted(pairs, key=lambda row: key("final", row["id"])):
        groups[pair["pool"] if pair["pool"] in QUOTA else ""].append(pair)
    for source, rows in sorted(groups.items()):
        yield from rows[: QUOTA[source]["pairs"]] if source else rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = private_directory(args.root)
    limit, counts = CONFIG["human"], Counter()
    records, near = excluded(root)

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
    pairs = chain(graded, people, titled(candidates))
    rows = list(selected(cleaned(pairs, near, counts)))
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
        [{**doc, "key": digest(f"{doc['id']}|{doc['text']}")} for doc in pool],
    )
    for (source, reason), count in sorted(counts.items()):
        print(source, reason, count)


if __name__ == "__main__":
    main()
