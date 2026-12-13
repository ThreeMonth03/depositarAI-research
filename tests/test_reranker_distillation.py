"""Synthetic coverage for the board-independent Issue 13 contracts."""

import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reranker.distil_data import decode_groups, train_indices, verify_scores
from reranker.distil_evaluation import validate_pool
from reranker.distil_metrics import compare, passes, ranked_ids
from reranker.distil_model import RECIPE, SETTINGS, TEACHER_HASH, verify_model

FIXTURE = Path(__file__).with_name("fixtures") / "rr13-pools.jsonl"


def group(query, doc):
    return {
        "query": query,
        "positive": {
            "source": "catalog",
            "id": doc,
            "text": "Positive passage.",
        },
        "negatives": [
            {
                "source": "catalog",
                "id": doc + "-other",
                "text": "Other passage.",
            }
        ],
    }


class RerankerDistillationTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            json.loads(line) for line in FIXTURE.read_text().splitlines()
        ]

    def test_model_snapshot_checks_named_digest_entries(self):
        content = b"synthetic model fixture"
        files = [
            {
                "name": "config.json",
                "digest": hashlib.sha256(content).hexdigest(),
            }
        ]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(SETTINGS, {"fixture": {"files": files}}),
        ):
            root = Path(directory)
            path = root / "config.json"
            path.write_bytes(content)
            verify_model(root, "fixture")
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                verify_model(root, "fixture")

    def test_aligned_candidate_calls_and_cached_slots(self):
        validate_pool(self.rows[0])
        invalid = copy.deepcopy(self.rows[0])
        invalid["cache_hits"] = [0]
        with self.assertRaises(ValueError):
            validate_pool(invalid)

    def test_graded_gain_equivalence_and_input_order(self):
        baseline = [[3.0, 2.0, 1.0, 0.0], [1.0, 0.0]]
        candidate = [[1.0, 1.0, 2.0, 0.0], [1.0, 0.0]]
        self.assertEqual(
            ranked_ids(self.rows[0]["entries"], candidate[0]),
            ["c", "a", "b", "d"],
        )
        metrics = compare(self.rows, baseline, candidate)
        ideal = 3 + 1 / math.log2(3)
        score = (3 / math.log2(3) + 1 / math.log2(5)) / ideal
        self.assertAlmostEqual(metrics["student_ndcg_at_10"], (score + 1) / 2)
        self.assertEqual(metrics["teacher_anchor_top1"], 2)
        self.assertEqual(metrics["student_anchor_top1"], 1)
        self.assertEqual(metrics["student_unjudged_top10"], 1)

    def test_gate_checks_both_quality_margins_and_latency(self):
        cheaper = {"ndcg_delta": -0.01, "anchor_top1_delta": -2}
        better = {"ndcg_delta": 0.01, "anchor_top1_delta": 2}
        self.assertTrue(passes(cheaper, 0.50))
        self.assertFalse(passes(cheaper, 0.51))
        self.assertTrue(passes(better, 1.0))
        self.assertFalse(passes(better, 1.01))
        self.assertFalse(passes({**cheaper, "anchor_top1_delta": -3}, 0.49))

    def test_training_partition_blocks_duplicate_queries_and_documents(self):
        rows = [
            group("Library Hours", "library"),
            group("Library hours!", "museum"),
            group("museum hours", "library"),
            group("rail schedules", "trains"),
        ]
        serialized = b"\n".join(json.dumps(row).encode() for row in rows)
        self.assertEqual(
            train_indices(decode_groups(serialized), rows[:1]), [3]
        )

    def test_teacher_rows_are_digest_bound_and_finite(self):
        row = group("Library Hours", "library")
        artifact = {
            "groups_sha256": RECIPE["groups_sha256"],
            "teacher_weights_sha256": TEACHER_HASH,
            "logits": [[2.0, -1.0]],
        }
        self.assertEqual(verify_scores(artifact, [row]), [[2.0, -1.0]])
        for scores in ([[2.0]], [[2.0, float("inf")]], []):
            with self.assertRaises(ValueError):
                verify_scores({**artifact, "logits": scores}, [row])
