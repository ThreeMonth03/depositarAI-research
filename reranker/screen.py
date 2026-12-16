"""Read overlap references and verify the offline encoder inputs."""

import json

from embedding.artifacts import (
    private_directory,
    private_file,
    sha256,
)
from embedding.catalog import normalized
from embedding.dedup import (
    question_texts,
)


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
