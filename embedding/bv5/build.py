"""Select the final pairs with their hard negatives, and count everything.

`dropped.txt` lists pairs to leave out, without a reason: some overlap with a
question set, others are random. The next pair of the same source in the
seeded order takes the place.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import chain, zip_longest
from pathlib import Path

from embedding.artifacts import jsonl, private_directory, sha256, write_jsonl
from embedding.bv5.fetch import CONFIG
from embedding.bv5.sampling import key, pick
from embedding.catalog import clean

RULE = CONFIG["negatives"]
# Their texts come from Wikipedia, so they need a file under CC BY-SA.
WIKIPEDIA = ("drcd", "mkqa", "mrtydi", "names")


def selected(pairs, dropped):
    """Take the wanted number of each source in the seeded order."""
    groups = defaultdict(list)
    for pair in sorted(pairs, key=lambda row: key("final", row["id"])):
        if pair["id"] not in dropped:
            groups[pair["source"]].append(pair)
    for source, rows in sorted(groups.items()):
        size = CONFIG["quota"].get(source, {}).get("pairs", len(rows))
        yield from rows[:size]


def negatives(ranked, pool, gone, limit, counts):
    """Split the candidates into trusted negatives and possible answers.

    Trusted ones alternate between BM25 and the base model. A candidate may be
    a real answer if its score isn't clearly below that of the right document.
    """
    trusted, answers = {"bm25": [], "dense": []}, []
    for found in ranked["candidates"]:
        doc = pool[found["key"]]
        if doc["id"] in gone:
            continue
        counts["candidates"] += 1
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


def plain_query(record):
    """Return the title or the tags, as the training set before had them."""
    tags = [clean(tag) for tag in record["tags"]]
    if len(tags) >= 2 and pick((True, False), "plain", record["id"]):
        return " ".join(tags[:5])
    return record["title"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = private_directory(args.root)
    dropped = set((root / "dropped.txt").read_text().split())
    records = {
        f"{row['source']}/{row['id']}": row
        for row in jsonl(root / "candidates.jsonl")
    }
    pool = {doc["key"]: doc for doc in jsonl(root / "pool.jsonl")}
    ranked = {row["id"]: row for row in jsonl(root / "ranked.jsonl")}
    pairs = list(jsonl(root / "pairs.jsonl"))
    # A document that was dropped isn't used as a negative either.
    gone = dropped | {
        pair["document"]["id"] for pair in pairs if pair["id"] in dropped
    }
    ours, plain, counts = [], [], defaultdict(Counter)
    for pair in selected(pairs, dropped):
        found = counts[f"{pair['source']} {pair['language']}"]
        # People graded the documents of an NTCIR topic as wrong.
        graded = pair["pool"].startswith(f"{pair['source']}/")
        limit = math.inf if graded else RULE["limit"]
        rows, answers = negatives(ranked[pair["id"]], pool, gone, limit, found)
        item = {
            name: pair[name]
            for name in ("id", "source", "language", "query", "document")
        }
        item["negatives"] = rows
        item["known"] = sorted({*pair["known"], *answers})
        ours.append(item)
        record = records.get(pair["document"]["id"])
        # The topics of NTCIR have records of the same portal, but people
        # wrote their questions.
        if record and pair["pool"] == pair["source"]:
            found["written"] += 1
            found["later chunk"] += record["chunk"] > 0
            plain.append({**item, "query": plain_query(record)})
        else:
            plain.append(item)
        found["pairs"] += 1
        found[f"{len(rows)} negatives"] += 1
    write_jsonl(root / "ours.jsonl", ours)
    write_jsonl(root / "plain.jsonl", plain)
    for name, wanted in (("wikipedia", True), ("portals", False)):
        rows = [row for row in ours if (row["source"] in WIKIPEDIA) is wanted]
        write_jsonl(root / f"ours-{name}.jsonl", rows)
    families = Counter(row["document"]["family"] for row in ours)
    report = {
        "pairs": len(ours),
        "largest family": families.most_common(1)[0][1],
        "ours": sha256(root / "ours.jsonl"),
        "plain": sha256(root / "plain.jsonl"),
        "sources": {name: dict(row) for name, row in sorted(counts.items())},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
