"""Build private Arm R candidates from local, versioned train releases."""

import argparse
import json
import os
import tomllib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from embedding.artifacts import (
    private_directory,
    private_file,
    product_window,
    sample_key,
    sha256,
    write_jsonl,
)
from embedding.retrieval import (
    beir_pairs,
    miracl_files,
    miracl_pairs,
    span_pairs,
    unique_pairs,
)

CONFIG = Path(__file__).with_name("arm_r.toml")


def configurations():
    return tomllib.loads(CONFIG.read_text(encoding="utf-8"))["sources"]


def miracl_groups(inputs, quotas, files):
    from opencc import OpenCC

    convert = OpenCC("s2twp").convert
    for language, quota in quotas.items():
        source_lang = "zh" if language == "zh-Hant" else language
        paths = miracl_files(inputs, source_lang)
        files.extend(paths)
        candidates = sorted(
            miracl_pairs(paths, source_lang, convert),
            key=lambda item: sample_key(
                item["query"] + "\0" + item["document"]["id"]
            ),
        )
        yield from unique_pairs(candidates, quota, extra_positives=True)


def source_pairs(work, source, conf, files):
    inputs = private_directory(work / "inputs")
    if source == "miracl":
        return list(miracl_groups(inputs, conf["quota"], files))
    path = private_file(inputs / conf["file"])
    files.append(path)
    (quota,) = conf["quota"].values()
    if source in {"drcd", "squad"}:
        return span_pairs(path, source, quota)
    return beir_pairs(path, quota)


def record_provenance(item, source, credit):
    language = item["language"]
    namespace = f"{source}/{language}/"
    item.update(
        source=source,
        quota_language=language,
        query_transform=(
            "OpenCC s2twp"
            if source == "miracl" and language == "zh-Hant"
            else "original"
        ),
    )
    # Phase 2 groups documents by ID across sources and languages.
    for doc in [item["document"], *item["negatives"]]:
        doc["id"] = namespace + doc["id"]
        doc["family"] = namespace + doc["family"]
        doc["attribution"] = credit
    item["known"] = [namespace + key for key in item["known"]]


def build_source(work, source, conf):
    product_window()
    files = []
    rows = source_pairs(work, source, conf, files)
    for item in rows:
        record_provenance(item, source, conf["credit"])
    return rows, {
        **conf,
        "candidates": dict(Counter(row["language"] for row in rows)),
        "sha256": {path.name: sha256(path) for path in files},
    }


def main():
    os.umask(0o077)
    os.nice(19)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    work = private_directory(args.directory)
    rows, ledger = [], {}
    # Independent corpora build concurrently within the same CPU affinity.
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {
            source: pool.submit(build_source, work, source, conf)
            for source, conf in configurations().items()
        }
        for source, job in jobs.items():
            selected, ledger[source] = job.result()
            if not selected:
                raise ValueError(f"no usable training pairs for {source}")
            print(
                json.dumps({source: ledger[source]["candidates"]}), flush=True
            )
            rows.extend(selected)
    write_jsonl(work / "candidates.jsonl", rows)
    write_jsonl(work / "licences.json", [ledger])


if __name__ == "__main__":
    main()
