"""Check Phase 2 training, ranking preparation and blind pool contracts."""

import tempfile
import unittest
from pathlib import Path

from embedding.evaluate import corpus_inputs, dev_turns, one_record
from embedding.metrics import bootstrap, language_directions, turn_metrics
from embedding.pool import checked_ratings, missing_pairs, write_pool
from embedding.train import batch_inputs


def document(key, text):
    return {"id": key, "title": "", "text": text}


def rating(key, grade):
    return {
        "blind_id": key,
        "grade": grade,
        "undecidable": grade is None,
        "reason": "Synthetic evidence",
    }


class TrainingTests(unittest.TestCase):
    def test_shared_positive_masks_only_known_alternative(self):
        rows = [
            {
                "query": "fixture",
                "document": document("1", "one"),
                "negatives": [document("3", "negative")],
            },
            {
                "query": "fixture",
                "document": document("2", "two"),
                "negatives": [document("1", "alternate text")],
            },
            {
                "query": "other",
                "document": document("1", "one"),
                "negatives": [],
            },
        ]
        _, docs, labels, blocked = batch_inputs(rows)
        self.assertEqual(
            docs,
            [
                "title: none | text: one",
                "title: none | text: two",
                "title: none | text: negative",
            ],
        )
        self.assertEqual(labels, [0, 1, 0])
        self.assertEqual(set(blocked), {(0, 1), (1, 0)})


class MetricsTests(unittest.TestCase):
    def test_catalog_deduplicates_prompted_document_in_first_occurrence_order(
        self,
    ):
        corpus = {
            "unique_chunks": ["one", "two"],
            "datasets": [
                {"id": "1", "title": "", "chunks": [0, 1]},
                {"id": "2", "title": "", "chunks": [1, 0]},
                {"id": "3", "title": "fixture", "chunks": [1]},
            ],
        }
        self.assertEqual(
            corpus_inputs(corpus),
            (
                [
                    "title: none | text: one",
                    "title: none | text: two",
                    "title: fixture | text: two",
                ],
                [[0, 1], [1, 0], [2]],
            ),
        )

    def test_pool_adds_relevance_without_changing_anchors(self):
        before = turn_metrics(["new", "anchor"], ["anchor"], {"anchor": 2})
        after = turn_metrics(
            ["new", "anchor"], ["anchor"], {"anchor": 2, "new": 2}
        )
        self.assertEqual(after["anchor_at_10"], before["anchor_at_10"])
        self.assertLess(before["ndcg_at_10"], after["ndcg_at_10"])
        paired = bootstrap({"q": before}, {"q": after}, ["q"], samples=100)
        interval = paired["ndcg_at_10"]["interval_95"]
        self.assertEqual(interval, [paired["ndcg_at_10"]["delta"]] * 2)
        self.assertEqual(paired["recall_at_50"]["delta"], 0)

    def test_cross_lingual_requires_explicit_nonmatching_anchor_languages(
        self,
    ):
        query = {"text": "合成題目", "anchors": ["doc"]}
        self.assertEqual(
            language_directions(query, {"doc": {"language": ["eng"]}}),
            ["zh-to-en"],
        )
        self.assertEqual(
            language_directions(query, {"doc": {"language": ["eng", "zho"]}}),
            [],
        )
        self.assertEqual(language_directions(query, {}), [])

    def test_dev_only_and_history_order(self):
        case = {
            "case_id": "q",
            "turns": [{"turn": 1, "query": "a"}, {"turn": 2, "query": "b"}],
        }
        self.assertEqual(
            dev_turns({"split": "dev", "cases": [case]})["q/2"][
                "prior_user_turns"
            ],
            ["a"],
        )
        with self.assertRaises(ValueError):
            dev_turns({"split": "held-out", "cases": []})


class PoolTests(unittest.TestCase):
    def test_missing_union_excludes_grades_and_resolved_unknowns(self):
        queries = [
            {"key": "q", "grades": {"zero": 0}, "undecidable": ["unknown"]}
        ]
        cutoff = [str(i) for i in range(8)]
        ranks = {
            "A": {"q": ["zero", "unknown", *cutoff, "beyond"]},
            "B1": {"q": ["zero", "shared", *cutoff, "beyond"]},
            "B2": {"q": ["unknown", "shared", *cutoff, "beyond"]},
        }
        missing = missing_pairs(queries, ranks)
        self.assertEqual(missing["q", "shared"], {"B1", "B2"})
        self.assertEqual(len(missing), 9)
        self.assertFalse(
            {"zero", "unknown", "beyond"} & {key[1] for key in missing}
        )

    def test_blind_packet_only_exposes_opaque_pair_references(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            write_pool(
                path,
                {("q", "d"): {"B2", "A"}},
                {"q": {"query": "fixture", "prior_user_turns": []}},
                {},
                {"d": {"title": "fixture"}},
            )
            packet = one_record(path / "blind-packet.jsonl")
            mapping = one_record(path / "pool-map.jsonl")
        (pair,) = packet["pairs"]
        self.assertEqual(set(pair), {"blind_id", "turn", "dataset"})
        self.assertEqual(pair["blind_id"], mapping["blind_id"])
        self.assertNotIn("arms", packet)
        self.assertNotEqual(pair["turn"], mapping["turn_key"])

    def test_judgments_require_exact_valid_coverage(self):
        a = "a" * 64
        b = "b" * 64
        self.assertEqual(
            checked_ratings([rating(a, 0), rating(b, None)], {a, b})[b][
                "grade"
            ],
            None,
        )
        for rows in (
            [rating(a, 0)],
            [rating(a, 0), rating(a, 1)],
            [rating(a, True), rating(b, None)],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                checked_ratings(rows, {a, b})


if __name__ == "__main__":
    unittest.main()
