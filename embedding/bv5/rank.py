"""Rank hard negatives for each pair and score them with a reranker.

BM25 names the documents that look most like an answer, as in DPR
(https://arxiv.org/abs/2004.04906). We added those that the base model names.
The scores of a cross-encoder later remove the ones that may be real answers,
as in RocketQA (https://arxiv.org/abs/2010.08191). This step only ranks and
scores.
"""

import argparse
import json
from collections import defaultdict
from itertools import batched, islice
from pathlib import Path

from embedding.artifacts import jsonl, sha256
from embedding.catalog import grams, normalized, similar
from embedding.mine import BM25
from embedding.prompts import document_prompt, query_prompt

DEPTH = 5
TOKENS = 384
RERANKER_SHA256 = (
    "7d60ff24db62fe6a639c4c6f4aeac3a3b32ed20939ab72a0be4b019c2219e5e0"
)


def full(doc):
    return f"{doc['title']} {doc['text']}"


def best(order, pair, known, pool, copies):
    """Take the first documents that aren't known or nearly the same."""
    own = grams(normalized(full(pair["document"])))
    chosen, families = [], set()
    for index in order:
        doc = pool[index]
        if {doc["id"], doc["family"]} & known or doc["family"] in families:
            continue
        if similar(copies[index], own, 0.8):
            continue
        chosen.append(index)
        families.add(doc["family"])
        if len(chosen) == DEPTH:
            break
    return chosen


def candidates(pairs, pool, encoder):
    """Yield each pair with the positions of its candidates in the pool."""
    import numpy as np

    if not pool:
        # People graded no document of this topic as wrong.
        yield from ((pair, {"bm25": [], "dense": []}) for pair in pairs)
        return
    vectors = encoder.encode([document_prompt(doc) for doc in pool], TOKENS)
    queries = encoder.encode(
        [query_prompt(pair["query"]) for pair in pairs], TOKENS
    )
    lexical = BM25([full(doc) for doc in pool])
    copies = [grams(normalized(full(doc))) for doc in pool]
    family = {doc["id"]: doc["family"] for doc in pool}
    for pair, query in zip(pairs, queries, strict=True):
        known = {*pair["known"], pair["document"]["family"]}
        known |= {family[key] for key in pair["known"] if key in family}
        words = [i for i, _ in lexical.scores(pair["query"]).most_common(200)]
        dense = np.argsort(-(vectors @ query), kind="stable")[:200].tolist()
        yield (
            pair,
            {
                "bm25": best(words, pair, known, pool, copies),
                "dense": best(dense, pair, known, pool, copies),
            },
        )


class Reranker:
    def __init__(self, path):
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        if sha256(path / "model.safetensors") != RERANKER_SHA256:
            raise ValueError("reranker checksum mismatch")
        self.tokenizer = AutoTokenizer.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=True,
            padding_side="left",
        )
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                path,
                dtype=torch.float32,
                local_files_only=True,
                trust_remote_code=True,
                use_safetensors=True,
            )
            .eval()
            .to("cuda")
        )

    def scores(self, rows):
        """Score pairs of a query and a text. Similar lengths go together."""
        import torch

        texts = [
            f"question:{query} \n \n passage:{text}" for query, text in rows
        ]
        scores = [0.0] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for part in batched(order, 16):
            tokens = self.tokenizer(
                [texts[i] for i in part],
                padding=True,
                truncation=True,
                max_length=TOKENS,
                return_tensors="pt",
            ).to("cuda")
            with torch.inference_mode():
                found = self.model(**tokens).logits.reshape(-1).tolist()
            for index, score in zip(part, found, strict=True):
                scores[index] = score
        return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("pool", type=Path)
    parser.add_argument("base", type=Path, help="folder of the base model")
    parser.add_argument("reranker", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from embedding.model import Encoder

    pools, pairs = defaultdict(list), defaultdict(list)
    for doc in jsonl(args.pool):
        pools[doc["pool"]].append(doc)
    for pair in jsonl(args.pairs):
        pairs[pair["pool"]].append(pair)
    encoder, reranker = Encoder(args.base, "cuda"), Reranker(args.reranker)
    with args.output.open("w", encoding="utf-8") as stream:
        for name, group in pairs.items():
            pool = pools[name]
            for part in batched(candidates(group, pool, encoder), 64):
                lists, rows = [], []
                for pair, found in part:
                    chosen = dict.fromkeys(found["bm25"] + found["dense"])
                    lists.append(list(chosen))
                    docs = [pair["document"], *(pool[i] for i in chosen)]
                    rows += [(pair["query"], full(doc)) for doc in docs]
                scores = iter(reranker.scores(rows))
                for (pair, found), chosen in zip(part, lists, strict=True):
                    item = {
                        "id": pair["id"],
                        "positive": round(next(scores), 3),
                        "candidates": [
                            {
                                "key": pool[index]["key"],
                                "bm25": index in found["bm25"],
                                "dense": index in found["dense"],
                                "score": round(score, 3),
                            }
                            for index, score in zip(
                                chosen,
                                islice(scores, len(chosen)),
                                strict=True,
                            )
                        ],
                    }
                    print(json.dumps(item), file=stream, flush=True)


if __name__ == "__main__":
    main()
