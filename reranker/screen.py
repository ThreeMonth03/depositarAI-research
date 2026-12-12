"""Screen private groups against one split with the B-v4 CPU check."""

import argparse
import contextlib
import io
import json
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sample_key,
    settings,
    sha256,
    write_jsonl,
)
from embedding.catalog import normalized
from embedding.dedup import (
    cpu_encoder,
    fields,
    newest_mirrors,
    overlaps,
    pair_documents,
    question_texts,
)
from reranker.mining import product_cpu, product_window

STAGES = ("dev", "probe")
CHECKS = ("normalized_exact", "near_duplicate", "catalog_record")


def group_id(row):
    return sample_key(normalized(row["query"])).hex()


def training_fields(group):
    yield from fields(group)
    for doc in (group["document"], *group["negatives"]):
        yield from doc.get("tags", ())


def references(path, expected=None):
    data = json.loads(private_file(path).read_text(encoding="utf-8"))
    texts = question_texts(data, expected)
    if not texts or not all(
        isinstance(text, str) and normalized(text) for text in texts
    ):
        raise ValueError("invalid screening questions")
    turns = (
        (turn for case in data["cases"] for turn in case["turns"])
        if isinstance(data, dict)
        else ()
    )
    records = {f"catalog/{key}" for turn in turns for key in record_ids(turn)}
    return texts, records


def record_ids(turn):
    datasets = turn.get(
        "expected_datasets", turn.get("expected", {}).get("datasets", [])
    )
    if not isinstance(datasets, list):
        raise ValueError("invalid catalog references")
    for dataset in datasets:
        key = dataset.get("dataset_id", dataset.get("id"))
        if not isinstance(key, str) or not key.strip():
            raise ValueError("invalid catalog record id")
        yield key


def matching_groups(rows, refs, records, encode):
    conf = settings()
    hits = overlaps(
        (field for row in rows for field in training_fields(row)),
        refs,
        encode,
        conf["lexical_threshold"],
        conf["semantic_threshold"],
        check=product_window,
    )
    keys = {normalized(text) for text in refs}
    exact = {text for text in hits if normalized(text) in keys}
    near = hits - exact
    matches = {name: set() for name in CHECKS}
    for row in rows:
        fields = set(training_fields(row))
        key = group_id(row)
        if fields & exact:
            matches["normalized_exact"].add(key)
        if fields & near:
            matches["near_duplicate"].add(key)
        if any(doc["id"] in records for doc in pair_documents(row)):
            matches["catalog_record"].add(key)
    return matches


def overlap_model(model):
    root = private_directory(model)
    versions = {
        path.relative_to(root).as_posix(): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and path.suffix in {".json", ".xml", ".bin", ".model"}
    }
    if sum(k.endswith(".xml") for k in versions) != 1:
        raise ValueError("expected one B-v4 CPU model graph")
    return versions


def verify_parent(path, previous, digest, question_digest, model):
    receipt = json.loads(private_file(path).read_text())
    if (
        receipt["stage"] != previous
        or receipt["output_sha256"] != digest
        or question_digest in receipt["question_set_hashes"]
        or receipt["model"] != model
    ):
        raise ValueError("unverified screening input")
    return [*receipt["question_set_hashes"], question_digest]


def exclude_mirrors(rows, snapshot, encode):
    if snapshot is None:
        return rows, {}
    counters = {}
    matches = newest_mirrors(
        rows,
        snapshot,
        counters,
        encode,
        settings(),
        check=product_window,
        id_prefix="catalog/",
    )
    return [
        row for row, match in zip(rows, matches, strict=True) if not match
    ], counters


def screen(args, encode=None):
    work = private_directory(args.work)
    input_path = private_file(args.groups)
    digest = sha256(input_path)
    if not (rows := list(jsonl(input_path))):
        raise ValueError("empty overlap input")
    question_digest = sha256(private_file(args.questions))
    model = overlap_model(args.cpu_model)
    question_hashes = (
        [question_digest]
        if args.stage == "dev"
        else verify_parent(args.parent, "dev", digest, question_digest, model)
    )
    refs, records = references(
        args.questions, "dev" if args.stage == "dev" else None
    )
    with contextlib.redirect_stdout(io.StringIO()):
        if encode is None:
            encode = cpu_encoder(args.cpu_model, args.threads)
        matches = matching_groups(rows, refs, records, encode)
        kept, mirrors = exclude_mirrors(rows, args.snapshot, encode)
        dropped = set().union(*matches.values())
        kept = [row for row in kept if group_id(row) not in dropped]
        product_window()
        if not kept or any(
            matching_groups(kept, refs, records, encode).values()
        ):
            raise ValueError("screening verification failed")
    output = work / f"after-{args.stage}.jsonl"
    write_jsonl(output, kept)
    receipt = {
        "stage": args.stage,
        "input_sha256": digest,
        "output_sha256": sha256(output),
        "inputs": len(rows),
        "questions": len(refs),
        "removed": len(rows) - len(kept),
        "kept": len(kept),
        "recheck_overlaps": 0,
        "model": model,
        "question_set_hashes": question_hashes,
        **{key: len(ids) for key, ids in matches.items()},
        **mirrors,
    }
    write_jsonl(work / f"{args.stage}-receipt.json", [receipt])
    print(json.dumps({k: v for k, v in receipt.items() if type(v) is int}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("groups", "work", "questions", "cpu-model"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    if args.stage == "dev" and not args.snapshot:
        parser.error("dev screening requires the public catalog snapshot")
    if args.stage != "dev" and (not args.parent or args.snapshot):
        parser.error("probe screening requires a parent receipt")
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            product_cpu(args.threads)
            screen(args)
    except Exception:
        parser.exit(2, "Private overlap check paused or failed.\n")


if __name__ == "__main__":
    main()
