"""Rank eligible source-local negatives by BM25 and base-model cosine."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    write_jsonl,
)
from embedding.catalog import grams, normalized, similar
from embedding.model import Encoder
from embedding.prompts import document_prompt, query_prompt


def terms(text):
    # Character trigrams give unsegmented languages a lexical index.
    key = normalized(text)
    return Counter(key[i : i + 3] for i in range(max(1, len(key) - 2)))


class BM25:
    def __init__(self, texts):
        self.index = defaultdict(list)
        documents = [terms(text) for text in texts]
        self.size = len(documents)
        average = sum(doc.total() for doc in documents) / self.size
        for idx, document in enumerate(documents):
            scale = 1.2 * (0.25 + 0.75 * document.total() / average)
            for term, freq in document.items():
                self.index[term].append((idx, freq * 2.2 / (freq + scale)))

    def scores(self, query):
        scores = Counter()
        for term in terms(query):
            hits = self.index.get(term, ())
            weight = math.log((self.size + 1) / (len(hits) + 0.5))
            for idx, freq in hits:
                scores[idx] += weight * freq
        return scores


def aliases(item):
    doc = item["document"]
    values = (
        doc["id"],
        doc["entity"],
        doc["title"],
        item["query"],
        doc["text"][:1400],
    )
    return {key for value in values if (key := normalized(value))}


def eligible(anchor, candidate, by_id=None):
    left, right = anchor["document"], candidate["document"]
    if anchor["source"] != candidate["source"]:
        return False
    excluded = {str(key) for key in anchor["excluded"]}
    if right["id"] in excluded or right["id"] == left["id"]:
        return False
    blocked = aliases(anchor) | {normalized(key) for key in excluded}
    if by_id is not None:
        for key in excluded:
            blocked.update(by_id.get(key, ()))
    if blocked & aliases(candidate):
        return False
    comparisons = [
        (left["title"], right["title"]),
        (left["text"], right["text"]),
    ]
    if any(
        a and b and similar(grams(normalized(a)), grams(normalized(b)), 0.82)
        for a, b in comparisons
    ):
        return False
    if "facets" in left:
        return portal_conflict(left, right) and not all(
            normalized(term) in normalized(right["text"])
            for term in anchor["query"].split(" | ")
        )
    return True


def portal_conflict(left, right):
    a, b = (grams(normalized(doc["title"])) for doc in (left, right))
    if not similar(a, b, 0.40):
        return False
    years = [
        set(re.findall(r"[0-9]{4}", doc["title"])) for doc in (left, right)
    ]
    if all(years) and years[0].isdisjoint(years[1]):
        return True
    return any(
        first and second and first != second
        for field, first in left["facets"].items()
        if (second := right["facets"].get(field))
    )


def mine_group(group, model):
    import numpy as np

    docs = [row["document"] for row in group]
    by_id = defaultdict(set)
    for row in group:
        by_id[row["document"]["id"]].update(aliases(row))
    vectors = model.encode([document_prompt(doc) for doc in docs], 128)
    queries = model.encode([query_prompt(row["query"]) for row in group], 64)
    lexical = BM25([doc["title"] + " " + doc["text"] for doc in docs])
    for idx, (anchor, query) in enumerate(zip(group, queries, strict=True)):
        scores = vectors @ query
        related = vectors @ vectors[idx]
        lexical_scores = lexical.scores(anchor["query"])
        dense_top = np.argsort(-scores, kind="stable")[:160]
        first = lexical_scores.most_common(80)
        if not first:
            first = lexical.scores(docs[idx]["text"]).most_common(80)
        lexical_top = [i for i, _ in first]
        negatives = []
        for rank in (lexical_top, dense_top):
            for cand in rank:
                if eligible(anchor, group[cand], by_id) and (
                    "facets" in docs[idx] or related[cand] < 0.82
                ):
                    if docs[cand] not in negatives:
                        negatives.append(docs[cand])
                        break
        yield {**anchor, "negatives": negatives}


def groups(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["source"], row["quota_language"]].append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = Encoder(args.model, "cuda")
    counts = {}
    rows = groups(jsonl(private_file(args.pairs)))

    def pairs():
        for (source, lang), group in rows.items():
            ready = list(mine_group(group, model))
            counts[f"{source}/{lang}"] = dict(
                Counter(len(row["negatives"]) for row in ready)
            )
            yield from ready

    write_jsonl(
        private_directory(args.output.parent) / args.output.name, pairs()
    )
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
