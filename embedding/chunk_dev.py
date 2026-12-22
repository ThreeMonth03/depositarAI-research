"""Compare CPU retrieval on the frozen Phase 2b development judgments."""

import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path

from embedding.artifacts import private_directory, private_file, sha256
from embedding.evaluate import (
    corpus_inputs,
    one_record,
    query_prompts,
    read_json,
    vector_artifact,
)
from embedding.metrics import METRICS, bootstrap, by_turn, mean_scores, rank
from embedding.pool import missing_pairs
from embedding.retrieve import read_texts, verify_host

BASELINES = {
    "A": "2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135",
    "C1": "6d0616c670b26201d9657267222a52a4abb09bad03f2c83d7e1ee080b84431f9",
}
DEV_METRICS = ("anchor_at_1", *METRICS)


def score(queries, rankings, latencies):
    keys = [query["key"] for query in queries]
    turns = {}
    for arm, arm_rankings in rankings.items():
        turns[arm] = by_turn(queries, arm_rankings)
        for query in queries:
            key = query["key"]
            first = arm_rankings[key][:1]
            anchors = query["anchors"]
            turns[arm][key]["anchor_at_1"] = (
                int(bool(set(anchors).intersection(first)))
                if anchors
                else None
            )
    missing = missing_pairs(queries, rankings)
    return {
        "turns": len(keys),
        "unjudged_top10_union": len(missing),
        "arms": {
            arm: {
                **mean_scores(values, keys, metrics=DEV_METRICS),
                "query_p50_ms": latencies[arm],
                "unjudged_top10": sum(
                    arm in arms for arms in missing.values()
                ),
            }
            for arm, values in turns.items()
        },
        "paired": {
            f"{second}-{first}": bootstrap(
                turns[first], turns[second], keys, metrics=DEV_METRICS
            )
            for first, second in combinations(turns, 2)
        },
    }


def load_dev(dev, corpus_path):
    index = one_record(dev / "extended-evaluation.jsonl")
    corpus_path = private_file(corpus_path)
    if sha256(corpus_path) != index["corpus_sha256"]:
        raise ValueError("frozen catalog digest mismatch")
    corpus = read_json(corpus_path)
    prompts, offsets = corpus_inputs(corpus)
    if offsets != index["offsets"] or prompts != read_texts(
        dev / "public-documents.json.gz"
    ):
        raise ValueError("catalog chunk mapping differs from the dev freeze")
    if query_prompts(index["queries"]) != read_texts(
        dev / "prompted-queries.json"
    ):
        raise ValueError("query order differs from the dev freeze")
    for name, key in (
        ("public-documents.json.gz", "documents_sha256"),
        ("prompted-queries.json", "prompted_queries_sha256"),
    ):
        if sha256(private_file(dev / name)) != index[key]:
            raise ValueError("prompt file digest differs from the dev freeze")
    return corpus, index, len(prompts)


def compare(dev, corpus_path, vectors, weights):
    corpus, index, documents = load_dev(dev, corpus_path)
    queries = index["queries"]
    tokenizer_digest = sha256(private_file(dev / "tokenizer.json"))
    rankings, latencies = {}, {}
    for arm, digest in weights.items():
        doc_vectors, doc_receipt = vector_artifact(
            vectors / f"{arm}-docs.npy",
            index["documents_sha256"],
            "cpu",
            documents,
        )
        query_vectors, query_receipt = vector_artifact(
            vectors / f"{arm}-queries.npy",
            index["prompted_queries_sha256"],
            "cpu",
            len(queries),
        )
        for receipt in (doc_receipt, query_receipt):
            if (receipt["weights_sha256"], receipt["tokenizer_sha256"]) != (
                digest,
                tokenizer_digest,
            ):
                raise ValueError(
                    "embedding model or tokenizer digest mismatch"
                )
        p50 = query_receipt["query_p50_ms"]
        if not math.isfinite(p50) or p50 <= 0:
            raise ValueError("invalid query latency receipt")
        latencies[arm] = p50
        rankings[arm] = rank(
            corpus, index["offsets"], doc_vectors, queries, query_vectors
        )
    return score(queries, rankings, latencies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("vectors", type=Path)
    parser.add_argument("--refit-digest")
    parser.add_argument("--candidate-digest")
    args = parser.parse_args()
    verify_host("cpu")
    weights = BASELINES.copy()
    if args.refit_digest:
        weights["C1-refit"] = args.refit_digest
    if args.candidate_digest:
        weights["C2-chunk"] = args.candidate_digest
    json.dump(
        compare(
            args.dev,
            args.corpus,
            private_directory(args.vectors),
            weights,
        ),
        sys.stdout,
        indent=2,
    )
    print()


if __name__ == "__main__":
    main()
