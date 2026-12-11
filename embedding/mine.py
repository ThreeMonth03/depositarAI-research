"""Rank eligible source-local negatives by BM25 and base-model cosine."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from embedding.artifacts import jsonl, private_file, settings, write_jsonl
from embedding.catalog import grams, normalized, similar
from embedding.model import Encoder, document_prompt, query_prompt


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
    return {
        normalized(s)
        for s in (
            doc["entity"],
            doc["title"],
            item["query"],
            doc["text"][:1400],
        )
        if normalized(s)
    }


def eligible(anchor, candidate):
    left, right = anchor["document"], candidate["document"]
    if anchor["source"] != candidate["source"]:
        return False
    if right["id"] in {left["id"], *anchor["excluded"]}:
        return False
    if aliases(anchor) & aliases(candidate):
        return False
    comparisons = [
        (left["title"], right["title"]),
        (left["text"], right["text"]),
    ]
    return not any(
        a and b and similar(grams(normalized(a)), grams(normalized(b)), 0.82)
        for a, b in comparisons
    )


def mine_group(group, model, quota):
    import numpy as np

    docs = [row["document"] for row in group]
    corpus = [document_prompt(doc) for doc in docs]
    vectors = model.encode(corpus, 128)
    queries = model.encode([query_prompt(row["query"]) for row in group], 64)
    lexical = BM25([doc["title"] + " " + doc["text"] for doc in docs])
    kept = 0
    for idx, (anchor, query) in enumerate(zip(group, queries, strict=True)):
        scores = vectors @ query
        related = vectors @ vectors[idx]
        lexical_scores = lexical.scores(anchor["query"])
        dense_top = np.argsort(-scores, kind="stable")
        first = lexical_scores.most_common(80)
        if not first:
            first = lexical.scores(docs[idx]["text"]).most_common(80)
        lexical_top = [i for i, _ in first]
        # Cross-script labels may share zero terms with every other entity.
        backfill = list(dense_top[:120])
        negatives = []
        for rank in (lexical_top + backfill, dense_top):
            for cand in rank:
                if related[cand] < 0.82 and eligible(anchor, group[cand]):
                    if docs[cand] not in negatives:
                        negatives.append(docs[cand])
                        break
        if len(negatives) == 2:
            yield {**anchor, "negatives": negatives}
            kept += 1
        if kept >= quota:
            return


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
    quotas = settings()["sources"]
    counts = {}
    rows = groups(jsonl(private_file(args.pairs)))

    def pairs():
        for (source, lang), group in rows.items():
            ready = list(
                mine_group(group, model, quotas[source]["quota"][lang])
            )
            counts[f"{source}/{lang}"] = len(ready)
            print(
                json.dumps({"group": f"{source}/{lang}", "pairs": len(ready)}),
                flush=True,
            )
            yield from ready

    write_jsonl(args.output, pairs())
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
