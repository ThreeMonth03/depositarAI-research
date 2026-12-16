"""Check the Phase 1 handoff and the whole-family split contract."""

import tempfile
import unittest
from pathlib import Path

from embedding.artifacts import sha256, write_jsonl
from scopephase1.refreeze import partition_summary
from scopephase1.screen import (
    VALIDATION_FAMILIES,
    split_counts,
    verified_partitions,
)
from scopephase1.sft import coordinator_labels, sft_splits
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

    def test_screen_rejects_an_undersized_validation_family(self):
        labels = ("search", "out_of_scope", "unsafe")
        rows = [
            {
                "partition": partition,
                "construction": labels[index % 3],
                "question_family": family,
            }
            for partition, families in (
                ("train", ("a", "b", "c")),
                ("validation", sorted(VALIDATION_FAMILIES)),
            )
            for index, family in enumerate(families)
        ]
        self.assertEqual(
            partition_summary(rows, 1)["smallest_validation_family"], 1
        )
        with self.assertRaisesRegex(
            ValueError, "below the required row count"
        ):
            partition_summary(rows, 2)

    def test_sft_selects_checkpoint_families_within_train(self):
        labels = ("search", "out_of_scope", "unsafe")
        rows = [
            {"partition": partition, "question_family": family, "label": label}
            for partition, families in (
                ("train", ("a", "b", "c", "d")),
                ("validation", ("e",)),
            )
            for family in families
            for label in labels
        ]
        splits = sft_splits(rows)
        families = {
            name: {row["question_family"] for row in part}
            for name, part in splits.items()
        }
        self.assertEqual(families["validation"], {"e"})
        self.assertFalse(families["train"] & families["inner-validation"])
        self.assertEqual(sum(map(len, splits.values())), len(rows))

    def test_coordinator_decisions_match_the_pending_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            packet = Path(tmp) / "packet.json"
            result = Path(tmp) / "decisions.json"
            write_jsonl(packet, [{"rows": [{"id": "a"}, {"id": "b"}]}])
            receipt = {
                "packet_sha256": sha256(packet),
                "decisions": [{"id": "a", "label": "search"}],
            }
            write_jsonl(result, [receipt])
            with self.assertRaisesRegex(ValueError, "every pending id"):
                coordinator_labels(result, packet, {"a", "b"})
            receipt["decisions"].append({"id": "b", "label": None})
            write_jsonl(result, [receipt])
            self.assertEqual(
                coordinator_labels(result, packet, {"a", "b"}),
                {"a": "search", "b": None},
            )
            write_jsonl(packet, [{"rows": []}])
            with self.assertRaisesRegex(ValueError, "another packet"):
                coordinator_labels(result, packet, {"a", "b"})
