"""Run the coordinator's anchor-only evaluation against the Phase 2 catalog."""

import argparse
import hashlib
import json
import os
import secrets
import stat
import subprocess
import sys
import tomllib
import unicodedata
from contextlib import (
    contextmanager,
    redirect_stderr,
    redirect_stdout,
    suppress,
)
from pathlib import Path
from types import SimpleNamespace

from embedding.artifacts import private_file, product_window, sha256
from embedding.evaluate import (
    CONFIG,
    corpus_inputs,
    one_record,
    query_prompts,
    read_json,
    vector_artifact,
)
from embedding.metrics import bootstrap, mean_scores, rank
from embedding.retrieve import (
    DIMENSIONS,
    LlamaEncoder,
    token_order,
    verify_host,
    wait_for_cpu_window,
)

ARMS = ("A", "C1", "C2")
LEVELS = ("easy", "medium", "hard", "no_answer", "off_topic")
METRICS = ("anchor_at_10", "recall_at_20", "recall_at_50")
PINS = CONFIG["holdout"]
BATCH = 8
PORT = 38867


def normalize_query(value):
    """Apply the literal normalization used to prepare Phase 2 dev queries."""
    # Matches the product query compiler at 392f1ad9. All bidi controls
    # rejected by that compiler are in the Cc/Cf check.
    normalized = unicodedata.normalize("NFKC", value)
    if any(unicodedata.category(c) in ("Cc", "Cf") for c in normalized):
        raise ValueError
    if len(normalized) > 512 or len(normalized.encode("utf-8")) > 2048:
        raise ValueError
    literal = "".join(
        c if c == "_" or unicodedata.category(c)[0] in "LMN" else " "
        for c in normalized
    )
    terms = literal.split()
    if not 1 <= len(terms) <= 64:
        raise ValueError
    return " ".join(
        term.casefold() if term in {"AND", "OR", "NOT", "TO"} else term
        for term in terms
    )


def queries_from_deck(deck):
    """Use the same eligible current turns as the Phase 2 vector bakeoff."""
    if deck["split"] not in ("dev", "holdout"):
        raise ValueError
    queries = []
    for case in deck["cases"]:
        level = case["level"]
        if level not in LEVELS:
            raise ValueError
        for turn in case["turns"]:
            expected = turn["expected"]
            if expected["behavior"] != "search" or expected["status"] in {
                "待 #496 核對",
                "條件待確認",
            }:
                continue
            queries.append(
                {
                    "key": f"{case['case_id']}/{turn['turn']}",
                    "level": level,
                    # The dev ranker embeds the current user turn alone.
                    "text": normalize_query(turn["query"]),
                    "anchors": {
                        ref["dataset_id"]
                        for ref in expected["datasets"]
                        if ref["role"] == "anchor"
                    },
                }
            )
    if not queries or len({q["key"] for q in queries}) != len(queries):
        raise ValueError
    return queries


def match_dev_freeze(queries, prompts, deck_bytes, index):
    """Reproduce dev scoring with the original adjudicated anchor subset."""
    prompt_bytes = json.dumps(prompts, ensure_ascii=False).encode("utf-8")
    if (
        hashlib.sha256(deck_bytes).hexdigest() != index["questions_sha256"]
        or hashlib.sha256(prompt_bytes).hexdigest()
        != index["prompted_queries_sha256"]
    ):
        raise ValueError
    for query, frozen in zip(queries, index["queries"], strict=True):
        anchors = set(frozen["anchors"])
        if (
            query["key"] != frozen["key"]
            or query["level"] != frozen["level"]
            or not anchors <= query["anchors"]
        ):
            raise ValueError
        query["anchors"] = anchors


def load_queries(args):
    deck_bytes = args.questions.read_bytes()
    deck = json.loads(deck_bytes)
    queries = queries_from_deck(deck)
    prompts = query_prompts(queries)
    if deck["split"] == "dev":
        match_dev_freeze(
            queries,
            prompts,
            deck_bytes,
            one_record(args.work / "evaluation.jsonl"),
        )
    return queries, prompts


def encoder_options(args):
    product_window()
    verify_host("cpu")
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="8",
        MKL_NUM_THREADS="8",
        TOKENIZERS_PARALLELISM="false",
        CUDA_VISIBLE_DEVICES="",
        NVIDIA_VISIBLE_DEVICES="void",
    )
    probe = Path(__file__).with_name("split_probe.toml")
    tokenizer_sha256 = tomllib.loads(probe.read_text(encoding="utf-8"))[
        "probe"
    ]["baseline_tokenizer_sha256"]
    tokenizer = private_file(args.work / "tokenizer.json")
    if sha256(tokenizer) != tokenizer_sha256:
        raise ValueError
    server = str((args.work / "llama-cpu").resolve())
    version = subprocess.run(
        [server, "--version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
        timeout=15,
    ).stdout
    if PINS["llama_build"].encode() not in version:
        raise ValueError
    return SimpleNamespace(
        device="cpu",
        server=[server],
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        batch=BATCH,
        port=PORT,
    )


def load_catalog(bakeoff):
    corpus_path = private_file(bakeoff / "corpus.json.gz")
    if sha256(corpus_path) != PINS["corpus_sha256"]:
        raise ValueError
    corpus = read_json(corpus_path)
    _, offsets = corpus_inputs(corpus)
    return corpus, offsets


def load_documents(args, arm, tokenizer_sha256):
    if arm == "A":
        directory = args.baseline_work
        weights = args.bakeoff / "models" / "embeddinggemma-2" / "text-q8.gguf"
        expected = CONFIG["baseline_sha256"]
    else:
        directory = args.work
        weights = directory / "checkpoints" / f"{arm}-q8.gguf"
        expected = PINS[f"{arm.lower()}_sha256"]
    docs, receipt = vector_artifact(
        directory / f"{arm}-docs.npy",
        PINS["documents_sha256"],
        "gpu",
        CONFIG["catalog_documents"],
    )
    if (
        receipt["weights_sha256"] != expected
        or receipt["tokenizer_sha256"] != tokenizer_sha256
        or sha256(private_file(weights)) != expected
    ):
        raise ValueError
    return docs, weights


def encode(prompts, options):
    import numpy as np

    model = LlamaEncoder(options, subprocess.DEVNULL)
    try:
        sequences, order = token_order(model, prompts)
        values = np.empty((len(prompts), DIMENSIONS), dtype=np.float32)
        for start in range(0, len(order), options.batch):
            wait_for_cpu_window()
            indices = order[start : start + options.batch]
            values[indices] = model.batch([sequences[i] for i in indices])
        return values
    finally:
        model.close()


def rank_arms(args, options, queries, prompts):
    corpus, offsets = load_catalog(args.bakeoff)
    rankings = {}
    for arm in ARMS:
        product_window()
        docs, options.weights = load_documents(
            args, arm, options.tokenizer_sha256
        )
        vectors = encode(prompts, options)
        product_window()
        rankings[arm] = rank(corpus, offsets, docs, queries, vectors)
    return rankings


def anchor_scores(queries, rankings):
    scores = {}
    for query in queries:
        key, anchors = query["key"], query["anchors"]
        ranking = rankings[key]
        scores[key] = {
            "anchor_at_10": int(bool(anchors.intersection(ranking[:10])))
            if anchors
            else None,
            "recall_at_20": len(anchors.intersection(ranking[:20]))
            / len(anchors)
            if anchors
            else None,
            "recall_at_50": len(anchors.intersection(ranking[:50]))
            / len(anchors)
            if anchors
            else None,
        }
    return scores


def aggregate(queries, rankings):
    scores = {arm: anchor_scores(queries, rankings[arm]) for arm in ARMS}
    groups = {"overall": [query["key"] for query in queries]}
    for level in LEVELS:
        keys = [q["key"] for q in queries if q["level"] == level]
        if keys:
            groups[level] = keys
    return {
        group: {
            "turns": len(keys),
            "arms": {
                arm: mean_scores(scores[arm], keys, metrics=METRICS)
                for arm in ARMS
            },
            "paired_bootstrap": {
                f"{arm}-A": bootstrap(
                    scores["A"], scores[arm], keys, metrics=METRICS
                )
                for arm in ("C1", "C2")
            },
        }
        for group, keys in groups.items()
    }


@contextmanager
def open_output(path):
    path = path.expanduser().absolute()
    repo = Path(__file__).resolve().parents[1]
    if path.is_relative_to(repo) or path.resolve() != path:
        raise ValueError
    path.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if stat.S_IMODE(info.st_mode) != 0o700 or info.st_uid != os.geteuid():
            raise ValueError
        yield fd
    finally:
        os.close(fd)


def write_rankings(directory, queries, rankings):
    # Use the validated directory descriptor for creation and publication.
    temporary = f".rankings-{secrets.token_hex(16)}"
    fd = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
        dir_fd=directory,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for query in queries:
                key = query["key"]
                row = {
                    "key": key,
                    "ranks": {a: rankings[a][key] for a in ARMS},
                }
                print(json.dumps(row, ensure_ascii=False), file=stream)
        os.replace(
            temporary,
            "rankings.jsonl",
            src_dir_fd=directory,
            dst_dir_fd=directory,
        )
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory)


@contextmanager
def quiet():
    """Discard diagnostics, including output from native libraries."""
    stdout_fd, stderr_fd = os.dup(1), os.dup(2)
    try:
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            with redirect_stdout(sink), redirect_stderr(sink):
                yield
    finally:
        os.dup2(stdout_fd, 1)
        os.dup2(stderr_fd, 2)
        os.close(stdout_fd)
        os.close(stderr_fd)


def arguments(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name in (
        "questions",
        "work",
        "baseline-work",
        "bakeoff",
        "private-output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--arms", nargs=3, choices=ARMS, required=True)
    args = parser.parse_args(argv)
    if set(args.arms) != set(ARMS):
        raise ValueError
    return args


def main(argv=None):
    previous_umask = os.umask(0o077)
    code = "E_ARGS"
    try:
        with quiet():
            args = arguments(argv)
            code = "E_OUTPUT"
            with open_output(args.private_output) as directory:
                code = "E_RUNTIME"
                options = encoder_options(args)
                code = "E_INPUT"
                queries, prompts = load_queries(args)
                code = "E_EVALUATION"
                rankings = rank_arms(args, options, queries, prompts)
                report = json.dumps(aggregate(queries, rankings))
                code = "E_OUTPUT"
                write_rankings(directory, queries, rankings)
        print(report)
    except (Exception, SystemExit, KeyboardInterrupt):
        print(code, file=sys.stderr)
        return 2
    finally:
        os.umask(previous_umask)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
