"""Prepare blind Arm R spot checks and collect independent judgments."""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from embedding.arm_r import configurations
from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sample_key,
    write_jsonl,
)
from embedding.catalog import normalized

LABELS = {
    "positive": {"good", "bad", "unsure"},
    "negative": {"true_negative", "false_negative", "unsure"},
}


def document_text(doc):
    return f"{doc['title']}\n{doc['text']}".strip()


def round_robin(groups):
    """Give every language in a source a turn."""
    queues = [iter(rows) for _, rows in sorted(groups.items())]
    while queues:
        active = []
        for queue in queues:
            item = next(queue, None)
            if item is not None:
                yield item
                active.append(queue)
        queues = active


def sample(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for item in rows:
        groups[item["source"]][item["language"]].append(item)
    packet = []
    for source in configurations():
        per_lang = groups[source]
        for group in per_lang.values():
            group.sort(
                key=lambda item: sample_key(
                    f"arm-r-audit/1/{item['query']}/{item['document']['id']}"
                )
            )
        chosen = {}
        for item in round_robin(per_lang):
            chosen.setdefault(normalized(item["query"]), item)
        positives = 30 if source == "miracl" else 10
        negatives = 15 if source == "miracl" else 5
        candidates = list(chosen.values())
        if len(candidates) < positives + negatives:
            raise ValueError(f"insufficient audit rows for {source}")
        packet.extend(
            audit_item(item, "positive") for item in candidates[:positives]
        )
        packet.extend(
            audit_item(item, "negative")
            for item in candidates[positives : positives + negatives]
        )
    return sorted(packet, key=lambda entry: entry[0]["id"])


def audit_item(row, kind):
    doc = row["document"]
    item = {
        "id": sample_key(
            f"arm-r-audit/1/{kind}/{row['query']}/{doc['id']}"
        ).hex()[:16],
        "kind": kind,
        "query": row["query"],
        "document": document_text(
            doc if kind == "positive" else row["negatives"][0]
        ),
    }
    if kind == "negative":
        item["for_reference_positive"] = document_text(doc)
    return item, {
        "id": item["id"],
        "source": row["source"],
        "language": row["language"],
    }


def read_judge(path, items):
    results = {}
    for verdict in jsonl(private_file(path)):
        key = verdict["id"]
        if key not in items or key in results:
            raise ValueError("unexpected or repeated blind id")
        label, reason = verdict["label"], verdict["reason"]
        if label not in LABELS[items[key]["kind"]]:
            raise ValueError("unexpected label")
        if not isinstance(reason, str) or not 0 < len(reason.split()) < 20:
            raise ValueError("expected a reason under 20 words")
        results[key] = {"label": label, "reason": reason}
    if results.keys() != items.keys():
        raise ValueError("incomplete judgments")
    return results


def compare(work):
    items = {
        row["id"]: row
        for row in jsonl(private_file(work / "judge-items.jsonl"))
    }
    key = {
        row["id"]: row for row in jsonl(private_file(work / "judge-key.jsonl"))
    }
    if len(items) != 120 or items.keys() != key.keys():
        raise ValueError("invalid blind packet")
    first, second = [
        read_judge(work / f"judge{number}.jsonl", items) for number in (1, 2)
    ]
    disagreements = []
    by_source = defaultdict(lambda: defaultdict(Counter))
    for blind_id, item in items.items():
        left, right = first[blind_id], second[blind_id]
        bucket = by_source[key[blind_id]["source"]][item["kind"]]
        bucket.update([f"judge1_{left['label']}", f"judge2_{right['label']}"])
        if left["label"] != right["label"]:
            bucket["disagreed"] += 1
            disagreements.append(
                dict(
                    item,
                    **{
                        "source": key[blind_id]["source"],
                        "language": key[blind_id]["language"],
                        "judge1": left,
                        "judge2": right,
                    },
                )
            )
    write_jsonl(work / "disagreements.jsonl", disagreements)
    return by_source


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("action", choices=("sample", "compare"))
    args = parser.parse_args()
    work = private_directory(args.directory)
    if args.action == "sample":
        pairs = private_file(work / "training-dev-filtered.jsonl")
        packet = sample(jsonl(pairs))
        if len({item["id"] for item, _ in packet}) != 120:
            raise ValueError("duplicate audit ids")
        write_jsonl(work / "judge-items.jsonl", (item for item, _ in packet))
        write_jsonl(work / "judge-key.jsonl", (key for _, key in packet))
        counts = Counter(item["kind"] for item, _ in packet)
    else:
        counts = compare(work)
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
