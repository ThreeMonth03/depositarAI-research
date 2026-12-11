"""Check Phase 2 training, ranking preparation and blind pool contracts."""

import math
import tempfile
import unittest
from pathlib import Path

from embedding.artifacts import write_jsonl
from embedding.evaluate import corpus_inputs, dev_turns, one_record
from embedding.metrics import bootstrap, language_directions, turn_metrics
from embedding.pool import (
    checked_ratings,
    extended_queries,
    missing_pairs,
    score_phase,
    write_pool,
)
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
        one, two = document("1", "one"), document("2", "two")
        rows = [
            {"query": "other", "document": one, "negatives": []},
            {
                "query": "fixture",
                "document": one,
                "negatives": [document("3", "negative")],
            },
            {
                "query": "fixture",
                "document": two,
                "negatives": [document("1", "alternate text")],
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
        self.assertEqual(labels, [0, 0, 1])
        self.assertEqual(set(blocked), {(1, 1), (2, 0)})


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
        documents, offsets = corpus_inputs(corpus)
        self.assertEqual(offsets, [[0, 1], [1, 0], [2]])
        self.assertEqual(
            documents,
            [
                "title: none | text: one",
                "title: none | text: two",
                "title: fixture | text: two",
            ],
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

    def test_same_epoch_comparison_uses_the_requested_baseline(self):
        queries = [{"key": "q", "anchors": ["d"], "grades": {"d": 2}}]
        rankings = {
            "A": {"q": ["d"]},
            "B1": {"q": ["other", "d"]},
            "R1": {"q": ["d", "other"]},
        }
        phase = score_phase(
            queries, rankings, {"overall": ["q"]}, set(), [("B1", "R1")]
        )
        against_a = phase["paired_bootstrap"]["overall"]["R1"]["ndcg_at_10"]
        against_b = phase["additional_paired_bootstrap"]["R1-B1"]["ndcg_at_10"]
        self.assertEqual(against_a["delta"], 0)
        expected = 1 - 1 / math.log2(3)
        self.assertAlmostEqual(against_b["delta"], expected)
        self.assertEqual(against_b["interval_95"], [against_b["delta"]] * 2)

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
        turns = [{"turn": 1, "query": "a"}, {"turn": 2, "query": "b"}]
        cases = [{"case_id": "q", "turns": turns}]
        results = dev_turns({"split": "dev", "cases": cases})
        self.assertEqual(results["q/2"]["prior_user_turns"], ["a"])
        with self.assertRaises(ValueError):
            dev_turns({"split": "held-out", "cases": cases})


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

    def test_blind_agreement_merges_as_qrels_without_arbitration(self):
        missing = {("q", "d"): {"R1"}}
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            write_pool(
                path,
                missing,
                {"q": {"query": "fixture"}},
                {},
                {"d": {"title": "fixture"}},
            )
            packet = one_record(path / "blind-packet.jsonl")
            (pair,) = packet["pairs"]
            self.assertNotIn("arms", packet)
            self.assertEqual(set(pair), {"blind_id", "turn", "dataset"})
            self.assertNotEqual(pair["turn"], "q")
            for judge in (1, 2):
                write_jsonl(
                    path / f"judge-{judge}.json",
                    [{"judgments": [rating(pair["blind_id"], None)]}],
                )
            queries = [{"key": "q", "grades": {"zero": 0}, "undecidable": []}]
            rankings = {"A": {"q": ["zero"]}, "R1": {"q": ["d"]}}
            after, counts = extended_queries(path, queries, rankings)
            self.assertEqual(counts["A"]["newly_judged"], 0)
            self.assertEqual(counts["R1"]["undecidable"], 1)
            self.assertEqual(missing_pairs(after, rankings), {})
            self.assertEqual(queries[0]["undecidable"], [])

    def test_judgments_require_exact_valid_coverage(self):
        a = "a" * 64
        b = "b" * 64
        valid = checked_ratings([rating(a, 0), rating(b, None)], {a, b})
        self.assertIsNone(valid[b]["grade"])
        for rows in (
            [rating(a, 0)],
            [rating(a, 0), rating(a, 1)],
            [rating(a, True), rating(b, None)],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                checked_ratings(rows, {a, b})


if __name__ == "__main__":
    unittest.main()
