"""Verify the pre-screened #10 source bundle and its receipt chain."""

import argparse
import json
from pathlib import Path

from embedding.artifacts import private_file, sha256
from reranker.distil_model import RECIPE


def read(path):
    return json.loads(private_file(path).read_text(encoding="utf-8"))


def verify(dir_path, dev_recheck=None):
    manifest = dir_path / "manifest.json"
    data = dir_path / "groups.jsonl"
    source = read(manifest)
    dev = read(dir_path / "dev-receipt.json")
    probe = read(dir_path / "probe-receipt.json")
    sealed = read(dir_path / "sealed-counts.json")
    bundle = read(dir_path / "receipt.json")
    if (
        sha256(manifest) != RECIPE["bundle_manifest_sha256"]
        or bundle["manifest_sha256"] != RECIPE["bundle_manifest_sha256"]
        or sha256(private_file(data)) != RECIPE["groups_sha256"]
        or source["sha256"]["groups.jsonl"] != RECIPE["groups_sha256"]
    ):
        raise ValueError("the input does not match the screened #10 bundle")
    if (
        dev["stage"] != "dev"
        or probe["stage"] != "probe"
        or dev["output_sha256"] != probe["input_sha256"]
        or probe["output_sha256"] != bundle["screened_input_sha256"]
        or dev["recheck_overlaps"] != 0
        or probe["recheck_overlaps"] != 0
        or bundle["sealed_counts"] != sealed
        or bundle["query_groups"] != source["query_groups"]
    ):
        raise ValueError("incomplete dev, probe or sealed screening chain")
    if dev_recheck is not None and read(dev_recheck) != dev:
        raise ValueError("fresh dev recheck differs from the upstream receipt")
    return {
        "groups": source["query_groups"],
        "passages": source["passages"],
        "groups_with_negatives": source["groups_with_negatives"],
        "dev_removed": dev["removed"],
        "probe_removed": probe["removed"],
        "sealed_removed": sealed["overlapping_groups"],
        "fresh_dev_recheck": dev_recheck is not None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--dev-recheck", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.bundle, args.dev_recheck), sort_keys=True))


if __name__ == "__main__":
    main()
