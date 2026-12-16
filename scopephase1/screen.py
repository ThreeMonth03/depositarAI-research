"""Encode candidates separately from the private dev reference set."""

from collections import Counter

from embedding.artifacts import (
    jsonl,
    private_file,
    settings,
    sha256,
    write_jsonl,
)
from embedding.catalog import normalized
from embedding.dedup import Lexical, cpu_encoder
from reranker.screen import overlap_model, references
from scope12.overlap import checked_split, group, load_rows, texts

DEV_SHA256 = "a877dbac69e612e2cfa09683a56cdb0d295ca63e8dae42ebeaf525f2ecf87b35"
VALIDATION_FAMILIES = {
    "catalog-slug",
    "file-followup",
    "geography",
    "creative-instructions",
    "word-help",
    "fabricated-provenance",
}
PARTITIONS = ("train", "validation")


def field_keys(rows):
    return sorted(
        {text for row in rows for text in texts(row) if normalized(text)}
    )


def batches(keys, encode):
    import numpy as np

    return np.concatenate(
        [encode(keys[start : start + 32]) for start in range(0, len(keys), 32)]
    )


def candidate_vectors(groups, model, work, threads):
    import numpy as np

    rows = load_rows(groups)
    keys = field_keys(rows)
    index = work / "vector-index.json"
    write_jsonl(
        index,
        [
            {
                "groups_sha256": sha256(groups),
                "model": overlap_model(model),
                "keys": keys,
            }
        ],
    )
    # Length bucketing matches the existing #12 screen's candidate batching.
    ordered = sorted(keys, key=len)
    vectors = batches(ordered, cpu_encoder(model, threads))
    lookup = {text: i for i, text in enumerate(ordered)}
    output = work / "candidate-vectors.npy"
    with output.open("xb") as handle:
        np.save(
            handle, vectors[[lookup[key] for key in keys]], allow_pickle=False
        )
    partitioned, removed = split(
        rows, {text: vectors[i] for text, i in lookup.items()}
    )
    partition_path = work / "partitioned.jsonl"
    write_jsonl(partition_path, partitioned)
    summary = {
        "input_sha256": sha256(groups),
        "index_sha256": sha256(index),
        "vectors_sha256": sha256(output),
        "partitioned_sha256": sha256(partition_path),
        "cross_partition_removed": removed,
    }
    write_jsonl(work / "candidate-receipt.json", [summary])
    return summary


def load_vectors(groups, work):
    import numpy as np

    (index,) = jsonl(private_file(work / "vector-index.json"))
    keys = field_keys(load_rows(groups))
    if index["groups_sha256"] != sha256(groups) or index["keys"] != keys:
        raise ValueError("candidate vector index is for a different input")
    vectors = np.load(
        private_file(work / "candidate-vectors.npy"), allow_pickle=False
    )
    if (
        vectors.ndim != 2
        or len(vectors) != len(keys)
        or not np.isfinite(vectors).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-4)
    ):
        raise ValueError("invalid candidate vectors")
    return dict(zip(keys, vectors, strict=True)), index["model"]


def dev_vectors(dev, model, prior_receipt, work):
    import numpy as np

    (prior,) = jsonl(private_file(prior_receipt))
    digest = sha256(private_file(dev))
    model_digest = overlap_model(model)
    if digest != DEV_SHA256 or model_digest != prior["model"]:
        raise ValueError("dev or B-v4 model differs from #12")
    keys, _ = references(dev, "dev")
    vectors = batches(keys, cpu_encoder(model, 1))
    output = work / "dev-vectors.npy"
    with output.open("xb") as handle:
        np.save(handle, vectors, allow_pickle=False)
    summary = {
        "dev_sha256": digest,
        "reference_count": len(keys),
        "vectors_sha256": sha256(output),
    }
    write_jsonl(work / "reference-receipt.json", [summary])
    return summary


def split(rows, vectors):
    import numpy as np

    conf = settings()
    validation = [
        row for row in rows if row["question_family"] in VALIDATION_FAMILIES
    ]
    train = [
        row
        for row in rows
        if row["question_family"] not in VALIDATION_FAMILIES
    ]
    valid_queries = [row["query"] for row in validation]
    lexical = Lexical(valid_queries, conf["lexical_threshold"])
    valid_vectors = np.stack([vectors[query] for query in valid_queries])
    train_vectors = np.stack([vectors[row["query"]] for row in train])
    scores = (train_vectors @ valid_vectors.T).max(axis=1)
    records = {row["record"] for row in validation if row["record"]}
    excluded = {
        group(row)
        for row, score in zip(train, scores, strict=True)
        if row["record"] in records
        or lexical.matches(row["query"])
        or score >= conf["semantic_threshold"]
    }
    retained = [row for row in train if group(row) not in excluded]
    return (
        [dict(row, partition="train") for row in retained]
        + [dict(row, partition="validation") for row in validation],
        len(train) - len(retained),
    )


def split_counts(rows):
    counts = {partition: Counter() for partition in PARTITIONS}
    families = {partition: set() for partition in PARTITIONS}
    for row in rows:
        partition = row["partition"]
        counts[partition][row["construction"]] += 1
        families[partition].add(row["question_family"])
    if families["train"] & families["validation"]:
        raise ValueError("question families cross partitions")
    if any(len(counts[partition]) != 3 for partition in PARTITIONS):
        raise ValueError("every partition must cover all three classes")
    return counts, {
        partition: len(value) for partition, value in families.items()
    }


def verified_partitions(groups, directory):
    (receipt,) = jsonl(private_file(directory / "candidate-receipt.json"))
    for key, path in {
        "input_sha256": groups,
        "index_sha256": directory / "vector-index.json",
        "vectors_sha256": directory / "candidate-vectors.npy",
        "partitioned_sha256": directory / "partitioned.jsonl",
    }.items():
        if receipt[key] != sha256(private_file(path)):
            raise ValueError("research candidate artifact digest mismatch")
    return load_rows(directory / "partitioned.jsonl"), receipt


def screen(groups, dev, work, candidate_dir, prior_receipt):
    import numpy as np

    digest = sha256(private_file(dev))
    if digest != DEV_SHA256:
        raise ValueError("expected the pinned #12 dev split")
    candidate, model = load_vectors(groups, candidate_dir)
    (prior,) = jsonl(private_file(prior_receipt))
    if model != prior["model"]:
        raise ValueError("candidate model differs from #12")
    refs, records = references(dev, "dev")
    anchor_path = private_file(work / "dev-vectors.npy")
    (anchor_receipt,) = jsonl(private_file(work / "reference-receipt.json"))
    if anchor_receipt != {
        "dev_sha256": digest,
        "reference_count": len(refs),
        "vectors_sha256": sha256(anchor_path),
    }:
        raise ValueError("dev vector receipt mismatch")
    anchor_matrix = np.load(anchor_path, allow_pickle=False)
    anchors = dict(zip(refs, anchor_matrix, strict=True))

    def encode(keys):
        return np.stack(
            [
                anchors[key] if key in anchors else candidate[key]
                for key in keys
            ]
        )

    partitioned, candidate_receipt = verified_partitions(groups, candidate_dir)
    kept, flags = checked_split(partitioned, refs, records, encode)
    counts, families = split_counts(kept)
    output = work / "after-dev.jsonl"
    receipt = work / "dev-receipt.json"
    if output.exists() or receipt.exists():
        raise FileExistsError("use a fresh directory for each frozen manifest")
    write_jsonl(output, kept)
    summary = {
        "stage": "dev",
        "input_sha256": sha256(groups),
        "output_sha256": sha256(output),
        "dev_sha256": digest,
        "model": model,
        "removed": len(partitioned) - len(kept),
        "cross_partition_removed": candidate_receipt[
            "cross_partition_removed"
        ],
        "kept": len(kept),
        "kept_labels": Counter(row["construction"] for row in kept),
        "labels_by_partition": counts,
        "families_by_partition": families,
        **flags,
    }
    write_jsonl(receipt, [summary])
    return summary
