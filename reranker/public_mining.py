"""Mine ordering pairs from approved, previously screened public groups."""

from collections import Counter, defaultdict

from embedding.catalog import grams, normalized, similar
from embedding.filter_mined import filter_negatives
from embedding.mine import BM25
from reranker.mining import equivalent, product_window
from reranker.sources import LICENCES

RANK_DEPTH = 80
RRF_OFFSET = 60
MIN_QUERY_COSINE = 0.35
DUPLICATE_LIMIT = 0.82
NEGATIVE_TYPE = "public_hybrid"


def public_coverage(rows):
    return dict(
        sorted(
            Counter(
                row["language"]
                for row in rows
                if row["source"] in LICENCES and row["negatives"]
            ).items()
        )
    )


def eligible(group, candidate):
    positive = group["document"]
    if equivalent(positive, candidate) or candidate["id"] in group.get(
        "excluded", ()
    ):
        return False
    if not filter_negatives({**group, "negatives": [candidate]})["negatives"]:
        return False
    if group["source"] == "wikidata":
        left, right = (
            {normalized(label) for label in doc["text"].split(" | ")}
            for doc in (positive, candidate)
        )
        if left & right:
            return False
    for field in ("title", "text"):
        left, right = (normalized(doc[field]) for doc in (positive, candidate))
        if (
            left
            and right
            and similar(grams(left), grams(right), DUPLICATE_LIMIT)
        ):
            return False
    return True


def hybrid_ranks(lexical, dense_scores):
    import numpy as np

    dense = {
        int(index): RRF_OFFSET + rank
        for rank, index in enumerate(
            np.argsort(-dense_scores, kind="stable")[:RANK_DEPTH], 1
        )
        if dense_scores[index] >= MIN_QUERY_COSINE
    }
    scores = {
        index: 1 / (RRF_OFFSET + rank) + 1 / dense[index]
        for rank, (index, _) in enumerate(lexical.most_common(RANK_DEPTH), 1)
        if index in dense
    }
    return sorted(scores, key=lambda index: (-scores[index], index))


def encoded(texts, encode):
    import numpy as np

    batches = []
    for start in range(0, len(texts), 32):
        product_window()
        batches.append(encode(texts[start : start + 32]))
    return np.concatenate(batches)


def mine_corpus(groups, encode):
    docs = {}
    for group in groups:
        doc = group["document"]
        if docs.setdefault(doc["id"], doc) != doc:
            raise ValueError("inconsistent document in public corpus")
    index = {key: i for i, key in enumerate(docs)}
    docs = list(docs.values())
    vectors = encoded([doc["text"] for doc in docs], encode)
    lexical = BM25([f"{doc['title']} {doc['text']}" for doc in docs])
    anchors = [g for g in groups if g.get("query_kind") != "tags"]
    if not anchors:
        return
    queries = encoded([g["query"] for g in anchors], encode)
    for group, vector in zip(anchors, queries, strict=True):
        product_window()
        positive = index[group["document"]["id"]]
        terms = group["query"]
        if group["source"] == "wikidata":
            # Search both labels even when the query names only one.
            terms = group["document"]["text"]
        related = vectors @ vectors[positive]
        for candidate in hybrid_ranks(lexical.scores(terms), vectors @ vector):
            doc = docs[candidate]
            if related[candidate] < DUPLICATE_LIMIT and eligible(group, doc):
                yield group["query"], {**doc, "negative_type": NEGATIVE_TYPE}
                break


def mine_public(rows, encode):
    corpora = defaultdict(list)
    for row in rows:
        if row["source"] in LICENCES:
            corpora[row["source"]].append(row)
    mined = {
        query: doc
        for groups in corpora.values()
        for query, doc in mine_corpus(groups, encode)
    }
    return [
        {**row, "negatives": [mined[row["query"]]]}
        if row["source"] in LICENCES and row["query"] in mined
        else row
        for row in rows
    ]
