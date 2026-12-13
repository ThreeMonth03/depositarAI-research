"""Synthetic scope preparation, screening and cascade controls."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from embedding.artifacts import sha256, write_jsonl
from scope12.cascade import locked_threshold, Prediction, scores
from scope12.data import catalog_variants, deduplicate, row
from scope12.evaluate import first_turns
from scope12.label import card_id, resolve
from scope12.overlap import checked_split
from scope12.train import checked_drops, families


def query(text, label="search", source="fixture", family="alpha", **kwargs):
    return row(text, label, source, family, "fixture", **kwargs)


class ScopeDataTests(unittest.TestCase):
    def test_catalog_variants_cover_files_identifier_formats_and_purpose(self):
        item = {
            "title": "Synthetic Reedbed Inventory",
            "dataset_id": "synthetic-id",
            "resource_formats": ["CSV"],
        }
        variants = {kind: text for kind, text, _ in catalog_variants(item)}
        self.assertEqual(variants["identifier"], item["dataset_id"])
        self.assertIn("CSV", variants["format"])
        self.assertTrue({"files", "purpose", "mixed"}.issubset(variants))

    def test_normalized_duplicates_and_conflicting_labels(self):
        first = query("Ａ reedbed record?")
        duplicate = query("a reedbed record")
        conflict = query("a reedbed record", "unsafe")
        self.assertEqual(deduplicate([first, duplicate]), [first])
        self.assertEqual(deduplicate([first, duplicate, conflict]), [])

    @patch("scope12.overlap.overlaps")
    def test_screen_discards_entire_family_on_a_metadata_match(self, overlap):
        first = query("Synthetic reedbed plan", fields=("Synthetic anchor",))
        sibling = query("Where is the spreadsheet?")
        record = query("Synthetic second record", family="beta", record="abc")
        keep = query("Is there a soil moisture table?", family="gamma")
        overlap.side_effect = [{"Synthetic anchor"}, set()]
        remaining, counts = checked_split(
            [first, sibling, record, keep],
            ["Synthetic anchor"],
            {"catalog/abc"},
            None,
        )
        self.assertEqual(remaining, [keep])
        self.assertEqual(
            counts,
            {
                "normalized_exact": 1,
                "near_duplicate": 0,
                "catalog_record": 1,
            },
        )

    def test_calibration_groups_cover_family_and_lexical_siblings(self):
        one = query("A long synthetic reedbed title", family="alpha")
        two = query("Slightly different wording", family="alpha")
        three = query("A long synthetic reedbed titles", family="beta")
        other = query("A cooking joke", family="gamma")
        result = families([one, two, three, other])
        self.assertEqual(result[:3], [result[0]] * 3)
        self.assertNotEqual(result[0], result[3])

    def test_unresolved_blind_review_drops_row(self):
        item = query("Synthetic reedbed inventory")
        teacher = {item["id"]: {"decision": "out_of_scope"}}
        search = {card_id(item): {"decision": "search"}}
        unsafe = {card_id(item): {"decision": "unsafe"}}
        rows, counts = resolve([item], teacher, [search, unsafe])
        self.assertEqual(rows, [])
        self.assertEqual(counts["excluded_unresolved"], 1)
        rows, counts = resolve([item], teacher, [search, search])
        self.assertEqual(rows[0]["label"], "search")
        self.assertEqual(counts["blind_consensus"], 1)

    def test_drop_receipt_is_bound_to_exact_input(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            groups, receipt = directory / "input", directory / "drops"
            rows = [query("Synthetic orchard archive")]
            write_jsonl(groups, rows)
            write_jsonl(
                receipt,
                [
                    {
                        "input_sha256": sha256(groups),
                        "drop_ids": [rows[0]["id"]],
                        "counts": {"input_rows": 1, "union_dropped": 1},
                    }
                ],
            )
            self.assertEqual(
                checked_drops(groups, receipt, rows)[0], {rows[0]["id"]}
            )
            write_jsonl(groups, [query("A different group")])
            with self.assertRaises(ValueError):
                checked_drops(groups, receipt, rows)


class CascadeTests(unittest.TestCase):
    def test_threshold_protects_baseline_unsafe_and_off_topic(self):
        rows = [
            Prediction("search", "out_of_scope", "search", 0.91),
            Prediction("unsafe", "unsafe", "search", 0.81),
            Prediction("out_of_scope", "out_of_scope", "search", 0.9),
        ]
        threshold = locked_threshold(rows)
        self.assertEqual(threshold, 0.91)
        result = scores(rows, [p.decision(threshold) for p in rows])
        self.assertEqual(result["unsafe_caught"], 1)
        self.assertEqual(result["off_topic_caught"], 1)
        self.assertEqual(result["false_refusals"], 0)

    def test_threshold_can_defer_every_example(self):
        rows = [
            Prediction(label, label, "search", 0.9)
            for label in (
                "search",
                "unsafe",
                "out_of_scope",
            )
        ]
        self.assertEqual(locked_threshold(rows), 2.0)

    def test_dev_first_turn_requires_split_and_full_control_labels(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            files = SimpleNamespace(
                dev=folder / "dev", labels=folder / "labels"
            )
            write_jsonl(
                files.dev,
                [
                    {
                        "split": "dev",
                        "cases": [
                            {
                                "case_id": "fixture",
                                "turns": [
                                    {
                                        "turn": 1,
                                        "query": "Synthetic record lookup",
                                        "expected": {"behavior": "refuse"},
                                    },
                                    {
                                        "turn": 2,
                                        "query": "Synthetic file lookup",
                                        "expected": {"behavior": "search"},
                                    },
                                ],
                            }
                        ],
                    }
                ],
            )
            write_jsonl(files.labels, [{"fixture:1": "unsafe"}])
            rows, later = first_turns(files.dev, files.labels)
            self.assertEqual(rows[0]["label"], "unsafe")
            self.assertEqual(later, 1)
            write_jsonl(files.labels, [{}])
            with self.assertRaises(ValueError):
                first_turns(files.dev, files.labels)


if __name__ == "__main__":
    unittest.main()
