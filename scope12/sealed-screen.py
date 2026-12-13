"""Coordinator-only offline screen. The output contains drop IDs and counts."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


class PrivateParser(argparse.ArgumentParser):
    def error(self, _message):
        self.exit(2, "Invalid coordinator screening arguments.\n")


def screen(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from embedding.artifacts import (
        jsonl,
        private_directory,
        private_file,
        sha256,
        write_jsonl,
    )
    from embedding.dedup import cpu_encoder
    from reranker.mining import product_cpu
    from reranker.screen import overlap_model, references
    from scope12.overlap import checked_split, load_rows

    product_cpu(4)
    home = private_directory(args.drop_ids.parent)
    if args.drop_ids.exists() or args.drop_ids.is_symlink():
        raise ValueError("use a fresh drop-list destination")
    before = load_rows(args.groups)
    digest = sha256(args.groups)
    (parent,) = jsonl(private_file(args.groups.with_name("dev-receipt.json")))
    if (
        parent["stage"] != "dev"
        or parent["output_sha256"] != digest
        or parent["kept"] != len(before)
        or parent["model"] != overlap_model(args.cpu_model)
    ):
        raise ValueError("the dev receipt does not match the input")
    files = [args.heldout, *args.probe]
    hashes = {sha256(private_file(path)) for path in files}
    if len(hashes) != len(files) or parent["dev_sha256"] in hashes:
        raise ValueError("screen files must be disjoint inputs")

    encode = cpu_encoder(args.cpu_model, 4)
    heldout, heldout_checks = checked_split(
        before,
        *references(args.heldout, "holdout"),
        encode,
    )
    probe_queries, probe_records = [], set()
    for path in args.probe:
        queries, records = references(path)
        probe_queries.extend(queries)
        probe_records.update(records)
    probe, probe_checks = checked_split(
        before,
        probe_queries,
        probe_records,
        encode,
    )
    baseline = {row["id"] for row in before}
    heldout_drops = baseline - {row["id"] for row in heldout}
    probe_drops = baseline - {row["id"] for row in probe}
    drops = sorted(heldout_drops | probe_drops)
    counts = {
        "input_rows": len(before),
        "heldout_dropped": len(heldout_drops),
        "probe_dropped": len(probe_drops),
        "union_dropped": len(drops),
        "heldout_checks": heldout_checks,
        "probe_checks": probe_checks,
    }
    receipt = {"input_sha256": digest, "drop_ids": drops, "counts": counts}
    with TemporaryDirectory(dir=home) as directory:
        temporary = Path(directory) / "drops.json"
        write_jsonl(temporary, [receipt])
        os.link(temporary, args.drop_ids)
    return counts


def main():
    os.umask(0o077)
    os.environ["HF_HUB_OFFLINE"] = "1"
    parser = PrivateParser(description=__doc__)
    for name in ("heldout", "groups", "drop-ids", "cpu-model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--probe", type=Path, action="append", required=True)
    args = parser.parse_args()
    with (
        os.fdopen(os.dup(1), "w") as output,
        os.fdopen(os.dup(2), "w") as errors,
        open(os.devnull, "wb") as quiet,
    ):
        os.dup2(quiet.fileno(), 1)
        os.dup2(quiet.fileno(), 2)
        try:
            counts = screen(args)
        except Exception:
            print("Coordinator screening paused or failed.", file=errors)
            return 2
        print(json.dumps(counts, sort_keys=True), file=output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
