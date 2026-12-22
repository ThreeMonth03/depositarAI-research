"""Prepare and score the Phase 2b public train-versus-heldout probe."""

import argparse
import json
import os
import shutil
import tomllib
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

from embedding import probe_sources
from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sample_key,
    sha256,
    write_jsonl,
)
from embedding.catalog import normalized
from embedding.mine import BM25
from embedding.prompts import document_prompt, query_prompt
from embedding.retrieval import contains_answer
from embedding.retrieve import LlamaEncoder, verify_host
from embedding.train import batches

CONFIG = Path(__file__).with_name("split_probe.toml")


def public_urls(config):
    for name, suffix in (
        ("nq", ".zip"),
        ("drcd", "-dev.json"),
        ("squad", "-dev.json"),
    ):
        yield name + suffix, config[name]
    hub = "https://huggingface.co/datasets/miracl"
    labels = "/".join((hub, "miracl", "resolve", config["miracl_revision"]))
    cache = "/".join((hub, "nomiracl", "resolve", config["nomiracl_revision"]))
    for lang, name in config["miracl_languages"].items():
        dataset = f"miracl-v1.0-{lang}"
        for kind in ("topics", "qrels"):
            filename = f"{kind}.{dataset}-dev.tsv"
            yield filename, f"{labels}/{dataset}/{kind}/{filename}"
        yield (
            f"nomiracl-{lang}.jsonl.gz",
            "/".join((cache, "data", name, "corpus.jsonl.gz")),
        )


def fetch(config, output):
    for filename, url in public_urls(config):
        path = output / filename
        if path.exists():
            private_file(path)
            continue
        temporary = path.with_suffix(".partial")
        with urlopen(url, timeout=60) as source, temporary.open("wb") as sink:
            shutil.copyfileobj(source, sink)
        temporary.replace(path)


def eligible_gold(doc, query, language):
    return doc["text"].strip() and (
        not query.answers
        or contains_answer(doc["text"], query.answers, language)
    )


def gold_document(query, docs, language, seed):
    keys = sorted(
        query.positives & docs.keys(),
        key=lambda key: probe_sources.seeded_key(seed, query.key, key),
    )
    return next(
        (key for key in keys if eligible_gold(docs[key], query, language)),
        None,
    )


def candidate_ids(query, target, known, pool, index, language, config):
    titles = {normalized(doc["title"]) for doc in known} - {""}
    entities = {doc["entity"] for doc in known}
    seen_texts = {normalized(doc["text"]) for doc in known}
    scores = index.scores(query.text)
    order = sorted(
        range(len(pool)),
        key=lambda pos: (
            -scores[pos],
            probe_sources.seeded_key(
                config["seed"], query.key, pool[pos]["id"]
            ),
        ),
    )
    candidates = [target]
    for pos in order:
        doc = pool[pos]
        text = normalized(doc["text"])
        if (
            doc["id"] in query.positives
            or doc["entity"] in entities
            or normalized(doc["title"]) in titles
            or text in seen_texts
            or contains_answer(doc["text"], query.answers, language)
        ):
            continue
        seen_texts.add(text)
        candidates.append(doc["id"])
        if len(candidates) == config["distractors"] + 1:
            return sorted(candidates, key=sample_key)
    raise ValueError("insufficient distinct distractors")


def build_cases(queries, docs, language, config):
    seed = config["seed"]
    docs = {
        key: dict(doc, text=doc["text"][: config["document_characters"]])
        for key, doc in docs.items()
    }
    targets = [
        (split, query, gold_document(query, docs, language, seed))
        for split, rows in zip(("train", "heldout"), queries, strict=True)
        for query in rows
    ]
    pool = [
        docs[key]
        for key in sorted(
            {key for _, _, key in targets if key is not None}, key=sample_key
        )
    ]
    if len(pool) <= config["distractors"]:
        raise ValueError("insufficient shared corpus passages")
    index = BM25([f"{doc['title']} {doc['text']}" for doc in pool])
    cases = [
        {
            "split": split,
            "query": query.text,
            "target": key,
            "candidates": candidate_ids(
                query,
                key,
                [docs[doc] for doc in query.positives & docs.keys()],
                pool,
                index,
                language,
                config,
            ),
        }
        for split, query, key in targets
        if key is not None
    ]
    return pool, cases


def load_source(name, spec, paths, config):
    seed, limit = config["seed"], config["queries_per_split"]
    if spec["kind"] == "beir":
        return probe_sources.beir_data(paths, spec["heldout"], seed, limit)
    if spec["kind"] == "miracl":
        return probe_sources.miracl_data(paths, spec["language"], seed, limit)
    return probe_sources.span_data(paths, name, seed, limit)


def prepare(work, arm_r, name, spec, config):
    paths = probe_sources.inputs_for(
        {"arm_r": arm_r, "public": work / "public"}, spec
    )
    queries, docs = load_source(name, spec, paths, config)
    lang = "zh-Hant" if name in {"drcd", "miracl-zh"} else "en"
    documents, cases = build_cases(queries, docs, lang, config)
    counts = {
        split: sum(case["split"] == split for case in cases)
        for split in ("train", "heldout")
    }
    if min(counts.values()) < config["queries_per_split"] * 0.9:
        raise ValueError(f"{name} has too few scorable queries: {counts}")
    review = {
        "source": name,
        "heldout": spec["heldout"],
        "distribution": spec.get("distribution"),
        "sampled": dict(zip(counts, map(len, queries), strict=True)),
        "scored": counts,
        "documents": len(documents),
        "sha256": {path.name: sha256(path) for path in paths},
    }
    write_jsonl(
        work / f"{name}-probe.jsonl",
        [{"documents": documents, "cases": cases, "receipt": review}],
    )
    print(json.dumps(review), flush=True)


def rank_gold(cases, documents, qvecs, dvecs):
    positions = {doc["id"]: idx for idx, doc in enumerate(documents)}
    scores = {"train": [], "heldout": []}
    for case, query in zip(cases, qvecs, strict=True):
        ids = case["candidates"]
        similarities = dvecs[[positions[key] for key in ids]] @ query
        ranked = sorted(
            zip(ids, similarities, strict=True), key=lambda pair: -pair[1]
        )
        rank = next(
            i for i, row in enumerate(ranked, 1) if row[0] == case["target"]
        )
        scores[case["split"]].append(
            (float(rank == 1), 1 / rank if rank <= 10 else 0.0)
        )
    return scores


def bootstrap_gap(scores, samples, seed):
    import numpy as np

    train, heldout = (np.array(scores[key]) for key in ("train", "heldout"))
    rng = np.random.default_rng(seed)
    train_draws = rng.integers(len(train), size=(samples, len(train)))
    held_draws = rng.integers(len(heldout), size=(samples, len(heldout)))
    distribution = train[train_draws].mean(axis=1) - heldout[held_draws].mean(
        axis=1
    )
    bounds = np.quantile(distribution, [0.025, 0.975], axis=0)
    return {
        metric: {
            "train": a,
            "heldout": b,
            "delta": a - b,
            "interval_95": bounds[:, pos].tolist(),
        }
        for pos, (metric, a, b) in enumerate(
            zip(
                ("recall@1", "mrr@10"),
                train.mean(axis=0),
                heldout.mean(axis=0),
                strict=True,
            )
        )
    }


def llama_vectors(model, texts, size):
    import numpy as np

    tokens = [row.ids for row in model.tokenizer.encode_batch(texts)]
    order = sorted(range(len(tokens)), key=lambda pos: len(tokens[pos]))
    vectors = np.empty((len(tokens), 768), dtype=np.float32)
    for indices in batches(order, size):
        vectors[indices] = model.batch([tokens[pos] for pos in indices])
    return vectors


def granite_encoder(directory):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModel.from_pretrained(
        directory,
        local_files_only=True,
        attn_implementation="sdpa",
        dtype=torch.float32,
        trust_remote_code=False,
    ).eval()

    def embed(texts):
        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=2048,
            return_tensors="pt",
        )
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state[:, 0]
            return torch.nn.functional.normalize(hidden, dim=1).numpy()

    return embed


def score_corpus(artifact, query_embed, doc_embed, config):
    docs, cases = artifact["documents"], artifact["cases"]
    qvecs = query_embed([row["query"] for row in cases])
    dvecs = doc_embed(docs)
    scores = rank_gold(cases, docs, qvecs, dvecs)
    return bootstrap_gap(scores, config["bootstrap_samples"], config["seed"])


def save_scores(work, name, label, identity, query_embed, doc_embed, config):
    artifact = private_file(work / f"{name}-probe.jsonl")
    output = work / f"{name}-{label}.jsonl"
    receipt = {
        "model_sha256": identity,
        "probe_sha256": sha256(artifact),
        "config_sha256": sha256(CONFIG),
        "probe_code_sha256": sha256(Path(__file__)),
    }
    if output.exists():
        (saved,) = jsonl(private_file(output))
        if saved["receipt"] != receipt:
            raise ValueError("existing scores came from different inputs")
        return
    (data,) = jsonl(artifact)
    scores = score_corpus(data, query_embed, doc_embed, config)
    write_jsonl(
        output,
        [
            {
                **data["receipt"],
                "model": label,
                "receipt": receipt,
                "metrics": scores,
            }
        ],
    )
    print(f"{name} {label} scored", flush=True)


def score_baseline(args, work, names, config):
    evaluation = CONFIG.with_name("evaluation.toml")
    identity = sha256(args.weights)
    if identity != tomllib.loads(evaluation.read_text())["baseline_sha256"]:
        raise ValueError("Phase 2 baseline checksum mismatch")
    if sha256(args.tokenizer) != config["baseline_tokenizer_sha256"]:
        raise ValueError("Phase 2 tokenizer checksum mismatch")
    llama = SimpleNamespace(**vars(args), device="cpu")
    with (work / "baseline.log").open("a") as log:
        with closing(LlamaEncoder(llama, log)) as model:

            def queries(texts):
                return llama_vectors(
                    model, list(map(query_prompt, texts)), args.batch
                )

            def documents(docs):
                return llama_vectors(
                    model, list(map(document_prompt, docs)), args.batch
                )

            for name in names:
                save_scores(
                    work, name, "A", identity, queries, documents, config
                )


def score_granite(args, work, names, config):
    import numpy as np

    identity = sha256(args.model / "model.safetensors")
    if identity != config["granite_sha256"]:
        raise ValueError("Granite control checksum mismatch")
    embed = granite_encoder(args.model)

    def queries(texts):
        return np.concatenate(
            [embed(batch) for batch in batches(texts, args.batch)]
        )

    def documents(docs):
        return queries([" ".join((doc["title"], doc["text"])) for doc in docs])

    for name in names:
        save_scores(
            work, name, "granite", identity, queries, documents, config
        )


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("fetch")
    prep = actions.add_parser("prepare")
    prep.add_argument("arm_r_inputs", type=Path)
    a = actions.add_parser("baseline")
    a.add_argument("weights", type=Path)
    a.add_argument("tokenizer", type=Path)
    a.add_argument("--server", nargs="+", required=True)
    a.add_argument("--port", type=int, default=38866)
    a.add_argument("--batch", type=int, default=8)
    g = actions.add_parser("granite")
    g.add_argument("model", type=Path)
    g.add_argument("--batch", type=int, default=16)
    for step in (prep, a, g):
        step.add_argument("--sources", nargs="+")
    return parser.parse_args()


def main():
    os.umask(0o077)
    args = arguments()
    settings = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    config = settings["probe"]
    work = private_directory(args.work)
    if args.action == "fetch":
        fetch(settings["public"], private_directory(work / "public"))
        return
    verify_host("cpu")
    names = args.sources or settings["sources"]
    if args.action == "prepare":
        for name in names:
            prepare(
                work,
                args.arm_r_inputs,
                name,
                settings["sources"][name],
                config,
            )
    elif args.action == "baseline":
        score_baseline(args, work, names, config)
    else:
        score_granite(args, work, names, config)


if __name__ == "__main__":
    main()
