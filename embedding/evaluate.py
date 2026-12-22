"""Prepare and rank an Arm B experiment before the blind pool comparison."""

import argparse
import gzip
import json
import os
import re
import tomllib
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from embedding.metrics import language_directions, query_language, rank
from embedding.prompts import document_prompt, query_prompt
from embedding.retrieve import DIMENSIONS, read_texts, verify_host

CONFIG = tomllib.loads(Path(__file__).with_name("evaluation.toml").read_text())


def checkpoint_name(value):
    if not re.fullmatch(r"A|[B-Z][12]", value):
        raise argparse.ArgumentTypeError("use A or an arm with epoch 1 or 2")
    return value


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(private_file(path), "rt", encoding="utf-8") as stream:
        return json.load(stream)


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    """Read the validation format of four-column TREC graded qrels."""
    qrels: dict[str, dict[str, int]] = {}
    with private_file(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            turn, iteration, dataset, grade = line.split()
            if iteration not in {"0", "Q0"} or grade not in {"0", "1", "2"}:
                raise ValueError("invalid qrels row")
            grades = qrels.setdefault(turn, {})
            if dataset in grades:
                raise ValueError("duplicate qrels pair")
            grades[dataset] = int(grade)
    return qrels


def corpus_inputs(corpus):
    """Apply the same prompts and first-occurrence order as #688's harness."""
    documents = {}
    offsets = []
    for dataset in corpus["datasets"]:
        chunks = [
            document_prompt(
                {"title": dataset["title"], "text": corpus["unique_chunks"][i]}
            )
            for i in dataset["chunks"]
        ]
        offsets.append(
            [documents.setdefault(text, len(documents)) for text in chunks]
        )
    return list(documents), offsets


def dev_turns(deck):
    if deck["split"] != "dev":
        raise ValueError("only the development split is allowed")
    prompts = {}
    for case in deck["cases"]:
        history = []
        for turn in case["turns"]:
            key = f"{case['case_id']}/{turn['turn']}"
            prompts[key] = {
                "query": turn["query"],
                "prior_user_turns": history.copy(),
            }
            history.append(turn["query"])
    return prompts


def query_prompts(queries):
    return [query_prompt(query["text"]) for query in queries]


def write_query_prompts(directory, queries):
    path = directory / "prompted-queries.json"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(
            query_prompts(queries),
            stream,
            ensure_ascii=False,
        )
    temporary.replace(path)


def prepare(args, directory):
    corpus = read_json(args.bakeoff / "corpus.json.gz")
    queries = read_json(args.bakeoff / "queries.json")
    inputs = read_json(args.bakeoff / "inputs.json")
    metadata = read_json(args.dev / "catalog-metadata.json")
    deck_file = args.dev / "dev.v2.json"
    qrel_file = args.dev / "qrels-dev-v2a-complete" / "dev.qrels"
    qrel_meta = read_json(qrel_file.with_suffix(".qrels.meta.json"))
    dev_turns(read_json(deck_file))
    texts, offsets = corpus_inputs(corpus)
    check_inputs(
        args, corpus, queries, inputs, qrel_meta, deck_file, qrel_file, texts
    )
    catalog = {dataset["id"]: dataset for dataset in metadata}

    for query in queries:
        query["language"] = query_language(query["text"])
        query["directions"] = language_directions(query, catalog)
        query["undecidable"] = qrel_meta["turns"][query["key"]]["undecidable"]
    newest = {row["id"] for row in jsonl(private_file(args.newest))}
    if len(newest) != CONFIG["newest_datasets"] or not newest <= {
        d["id"] for d in corpus["datasets"]
    }:
        raise ValueError(
            "newest-dataset list does not match the frozen catalog"
        )
    index = {
        "queries": queries,
        "offsets": offsets,
        "newest": sorted(newest),
        "documents_sha256": sha256(args.public_documents),
        "corpus_sha256": sha256(args.bakeoff / "corpus.json.gz"),
        "catalog_sha256": sha256(args.dev / "catalog-metadata.json"),
        "questions_sha256": sha256(deck_file),
        "qrels_sha256": sha256(qrel_file),
        "qrels_metadata_sha256": sha256(
            qrel_file.with_suffix(".qrels.meta.json")
        ),
    }
    write_query_prompts(directory, queries)
    index["prompted_queries_sha256"] = sha256(
        directory / "prompted-queries.json"
    )
    write_jsonl(directory / "evaluation.jsonl", [index])


def check_inputs(
    args, corpus, queries, inputs, qrel_meta, deck_file, qrel_file, texts
):
    expected = (
        CONFIG["catalog_manifest_sha256"],
        CONFIG["catalog_datasets"],
        CONFIG["catalog_chunks"],
        CONFIG["catalog_documents"],
        CONFIG["dev_search_turns"],
        CONFIG["dev_anchor_turns"],
    )
    actual = (
        inputs["manifest_sha256"],
        len(corpus["datasets"]),
        sum(len(dataset["chunks"]) for dataset in corpus["datasets"]),
        len(texts),
        len(queries),
        sum(bool(query["anchors"]) for query in queries),
    )
    if actual != expected or read_texts(args.public_documents) != texts:
        raise ValueError("input does not reproduce the frozen #688 harness")
    for label, match in (
        ("questions", sha256(private_file(deck_file))),
        ("qrels", sha256(private_file(qrel_file))),
    ):
        field = f"{label}_sha256"
        if not inputs[field] == qrel_meta[field] == match:
            raise ValueError("development split or qrels changed since #688")
    if (
        sha256(args.dev / "catalog-metadata.json")
        != qrel_meta["catalog_sha256"]
    ):
        raise ValueError(
            "judging metadata does not match the development freeze"
        )


def one_record(path):
    (record,) = jsonl(private_file(path))
    return record


def vector_artifact(path, dataset_sha256, device, rows):
    import numpy as np

    receipt = one_record(path.with_suffix(".receipt.jsonl"))
    expected = (device, dataset_sha256, rows, sha256(private_file(path)))
    actual = (
        receipt["device"],
        receipt["inputs_sha256"],
        receipt["rows"],
        receipt["vectors_sha256"],
    )
    if actual != expected:
        raise ValueError("vector receipt does not match the artifact")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.shape != (rows, DIMENSIONS) or values.dtype != np.float32:
        raise ValueError("unexpected vector shape or dtype")
    if not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-5):
        raise ValueError("vector artifact includes unnormalized rows")
    return values, receipt


def rank_arm(directory, bakeoff, arm):
    index = one_record(directory / "evaluation.jsonl")
    corpus_path = private_file(bakeoff / "corpus.json.gz")
    if sha256(corpus_path) != index["corpus_sha256"]:
        raise ValueError("frozen catalog changed")
    queries = index["queries"]
    documents, doc_info = vector_artifact(
        directory / f"{arm}-docs.npy",
        index["documents_sha256"],
        "gpu",
        CONFIG["catalog_documents"],
    )
    query_vectors, query_info = vector_artifact(
        directory / f"{arm}-queries.npy",
        index["prompted_queries_sha256"],
        "cpu",
        len(queries),
    )
    for field in ("tokenizer_sha256", "weights_sha256"):
        if query_info[field] != doc_info[field]:
            raise ValueError("document and query model identities differ")
    if (
        arm == "A"
        and query_info["weights_sha256"] != CONFIG["baseline_sha256"]
    ):
        raise ValueError("Arm A does not match the product model GGUF")
    rankings = rank(
        read_json(corpus_path),
        index["offsets"],
        documents,
        queries,
        query_vectors,
    )
    write_jsonl(
        directory / f"{arm}-ranked.jsonl",
        [{"arm": arm, "rankings": rankings, **query_info}],
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    stage = parser.add_subparsers(dest="stage", required=True)
    build = stage.add_parser("prepare")
    build.add_argument("bakeoff", type=Path)
    build.add_argument("dev", type=Path)
    build.add_argument("public_documents", type=Path)
    build.add_argument("newest", type=Path)
    ranking = stage.add_parser("rank")
    ranking.add_argument("bakeoff", type=Path)
    ranking.add_argument("arms", nargs="+", type=checkpoint_name)
    args = parser.parse_args()
    verify_host("cpu")
    directory = private_directory(args.work)
    if args.stage == "prepare":
        prepare(args, directory)
    else:
        for arm in dict.fromkeys(args.arms):
            rank_arm(directory, args.bakeoff, arm)


if __name__ == "__main__":
    main()
