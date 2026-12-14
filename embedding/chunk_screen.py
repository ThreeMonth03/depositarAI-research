"""Apply a coordinator drop receipt to matched whole and chunk pair files."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from embedding.artifacts import jsonl, private_file, sha256, write_jsonl
from embedding.chunk_data import CAP, write_recipe


def verify_digest(path, expected):
    if sha256(private_file(path)) != expected:
        raise ValueError("screen input digest mismatch")


def unique_index(rows, key):
    index = {}
    for row in rows:
        item = row[key]
        if item in index:
            raise ValueError("duplicate identifier in screen input")
        index[item] = row
    return index


def screen_inputs(screen, manifest_digest, dev):
    manifest = screen / "after-dev.jsonl"
    ledger = screen / "pair-counts.jsonl"
    verify_digest(manifest, manifest_digest)
    verify_digest(ledger, dev["pair_counts_sha256"])
    receipt = json.loads(
        private_file(screen / "coordinator-drops.json").read_bytes()
    )
    if receipt["input_sha256"] != manifest_digest:
        raise ValueError("coordinator receipt is for a different manifest")
    if dev["output_sha256"] != manifest_digest:
        raise ValueError("dev receipt is for a different manifest")
    groups = unique_index(jsonl(manifest), "id")
    by_query = unique_index(groups.values(), "query")
    counts = unique_index(jsonl(ledger), "id")
    drops = set(receipt["drop_ids"])
    summary = receipt["counts"]
    if (
        groups.keys() != counts.keys()
        or not drops <= groups.keys()
        or len(drops) != len(receipt["drop_ids"])
        or len(drops) != summary["union_dropped"]
        or len(groups) != summary["input_rows"]
    ):
        raise ValueError("screen counts or drop identifiers do not match")
    return by_query, counts, drops, summary


def pair_identity(row):
    return (
        row["query"],
        row["document"]["id"],
        tuple(doc["id"] for doc in row["negatives"]),
    )


def filter_pairs(whole, chunks, groups, ledger, drops):
    retained_whole, retained_chunks = [], []
    pairs, negatives = Counter(), Counter()
    with whole.open("rb") as first, chunks.open("rb") as second:
        for whole_line, chunk_line in zip(first, second, strict=True):
            query, doc, explicit = pair_identity(json.loads(whole_line))
            if (query, doc, explicit) != pair_identity(json.loads(chunk_line)):
                raise ValueError("whole and chunk pair identities differ")
            group_id = groups[query]["id"]
            pairs[group_id] += 1
            negatives[group_id] += len(explicit)
            if group_id not in drops:
                retained_whole.append(whole_line)
                retained_chunks.append(chunk_line)
    if pairs.keys() != ledger.keys() or any(
        (pairs[group], negatives[group])
        != (counts["pairs"], counts["explicit_negatives"])
        for group, counts in ledger.items()
    ):
        raise ValueError("pair file counts differ from the private ledger")
    return retained_whole, retained_chunks


def write_arm(output, arm, rows, document_tokens):
    pairs = output / f"{arm}.jsonl"
    recipe = output / f"{arm}.toml"
    with pairs.open("xb") as stream:
        stream.writelines(rows)
    digest = sha256(pairs)
    write_recipe(
        recipe, digest, pairs=len(rows), document_tokens=document_tokens
    )
    return {"pairs_sha256": digest, "recipe_sha256": sha256(recipe)}


def apply(screen, manifest_digest, whole, chunks, output):
    dev = json.loads(private_file(screen / "dev-receipt.json").read_bytes())
    verify_digest(whole, dev["b_v4_sha256"])
    verify_digest(chunks, dev["training_pairs_sha256"])
    groups, ledger, drops, summary = screen_inputs(
        screen, manifest_digest, dev
    )
    control, candidate = filter_pairs(whole, chunks, groups, ledger, drops)
    removed_pairs = sum(ledger[group]["pairs"] for group in drops)
    removed_negatives = sum(
        ledger[group]["explicit_negatives"] for group in drops
    )
    remaining_negatives = (
        sum(row["explicit_negatives"] for row in ledger.values())
        - removed_negatives
    )
    if not control:
        raise ValueError("the screen leaves no training pairs")
    output.mkdir(mode=0o700)
    result = {
        "manifest_sha256": manifest_digest,
        "input_queries": len(groups),
        "heldout_dropped": summary["heldout_dropped"],
        "probe_dropped": summary["probe_dropped"],
        "remaining_queries": len(groups) - len(drops),
        "removed_pairs": removed_pairs,
        "removed_negatives": removed_negatives,
        "remaining_pairs": len(control),
        "remaining_negatives": remaining_negatives,
        "C1-refit": write_arm(output, "C1-refit", control, 192),
        "C2-chunk": write_arm(output, "C2-chunk", candidate, CAP),
    }
    write_jsonl(output / "screened-fit.jsonl", [result])
    return result


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("manifest_sha256")
    parser.add_argument("whole", type=Path)
    parser.add_argument("chunks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            apply(
                args.screen,
                args.manifest_sha256,
                args.whole,
                args.chunks,
                args.output,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
