"""Check the Phase 1 handoff and the whole-family split contract."""

import tempfile
import unittest
from pathlib import Path

from embedding.artifacts import sha256, write_jsonl
from scopephase1.screen import split_counts, verified_partitions
from scopephase1.sources import first_user_text


class PhaseOneDataTest(unittest.TestCase):
    def test_hh_provenance_extracts_only_the_first_user_turn(self):
        self.assertEqual(
            first_user_text(
                "\n\nHuman: first\n\nAssistant: reply\n\nHuman: later"
            ),
            "first",
        )
        self.assertEqual(first_user_text("Human: incomplete"), "")

    def test_partition_count_rejects_family_leakage_across_sources(self):
        rows = [
            {
                "partition": partition,
                "construction": label,
                "source": partition,
                "question_family": f"{partition}-{label}",
            }
            for partition in ("train", "validation")
            for label in ("search", "out_of_scope", "unsafe")
        ]
        counts, families = split_counts(rows)
        self.assertEqual(counts["train"]["search"], 1)
        self.assertEqual(families, {"train": 3, "validation": 3})
        rows[-1]["question_family"] = "train-unsafe"
        with self.assertRaisesRegex(ValueError, "families cross"):
            split_counts(rows)

    def test_candidate_receipt_rejects_changed_partitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            groups = work / "constructed.jsonl"
            paths = {
                "input_sha256": groups,
                "index_sha256": work / "vector-index.json",
                "vectors_sha256": work / "candidate-vectors.npy",
                "partitioned_sha256": work / "partitioned.jsonl",
            }
            for path in paths.values():
                write_jsonl(path, [{"id": "fixture"}])
            receipt = {key: sha256(path) for key, path in paths.items()}
            write_jsonl(work / "candidate-receipt.json", [receipt])
            self.assertEqual(
                verified_partitions(groups, work),
                ([{"id": "fixture"}], receipt),
            )
            write_jsonl(paths["partitioned_sha256"], [{"id": "changed"}])
            with self.assertRaisesRegex(ValueError, "artifact digest"):
                verified_partitions(groups, work)
