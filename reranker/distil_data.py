"""Read the digest-bound #10 training groups and teacher score artifact."""

import hashlib
import json
import math

from embedding.catalog import normalized
from reranker.distil_model import CAP, RECIPE, TEACHER_HASH


def decode_groups(content):
    rows = [json.loads(line) for line in content.splitlines()]
    for row in rows:
        query = row["query"]
        docs = [row["positive"], *row["negatives"]]
        if not normalized(query) or not 1 <= len(docs) <= CAP:
            raise ValueError("invalid ranking group")
        if any(not doc["id"] or not doc["text"].strip() for doc in docs):
            raise ValueError("invalid ranking passage")
    if not rows:
        raise ValueError("empty group set")
    return rows


def verified_groups(content, expected):
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("group data digest mismatch")
    return decode_groups(content)


def pairs(group):
    return [
        (group["query"], doc["text"])
        for doc in (group["positive"], *group["negatives"])
    ]


def document_ids(group):
    return {
        (doc["source"], doc["id"])
        for doc in (group["positive"], *group["negatives"])
    }


def train_indices(groups, validation):
    queries = {normalized(row["query"]) for row in validation}
    docs = set().union(*(document_ids(row) for row in validation))
    return [
        index
        for index, row in enumerate(groups)
        if row["negatives"]
        and normalized(row["query"]) not in queries
        and document_ids(row).isdisjoint(docs)
    ]


def verify_scores(record, groups):
    if (
        record["groups_sha256"] != RECIPE["groups_sha256"]
        or record["teacher_weights_sha256"] != TEACHER_HASH
    ):
        raise ValueError("teacher score identity mismatch")
    for logits, group in zip(record["logits"], groups, strict=True):
        if len(logits) != len(pairs(group)) or not all(
            map(math.isfinite, logits)
        ):
            raise ValueError("invalid teacher score rows")
    return record["logits"]
