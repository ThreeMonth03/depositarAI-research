"""Boundary cases for the registered metrics and family resampling."""

import math
import unittest
from unittest.mock import patch

import numpy as np

from embedding.metrics import (
    family_bootstrap,
    fuse,
    means,
    question_metrics,
    rank,
    tied,
)


class BoundaryTests(unittest.TestCase):
    def test_tolerance_is_open_and_ids_are_unique(self):
        self.assertFalse(tied(1e-15))
        with self.assertRaisesRegex(ValueError, "unique"):
            rank(["a", "a"], [[0], [1]], np.eye(2), np.eye(2))

    def test_cutoffs_include_the_last_position(self):
        ids = list(range(51))
        for place in (10, 20, 21, 50, 51):
            key = ids[place - 1]
            row = question_metrics(ids, {key: 2}, {key})
            self.assertEqual(row["recall_at_20"], int(place <= 20))
            self.assertEqual(row["recall_at_50"], int(place <= 50))
            if place == 10:
                self.assertEqual(row["mrr_at_10"], 0.1)
                self.assertEqual(row["success_at_10"], 1)
                self.assertAlmostEqual(row["ndcg_at_10"], 1 / math.log2(11))
        # Eleven relevant documents, ten returned in ideal order.
        row = question_metrics(ids, dict.fromkeys(ids[:11], 1), set())
        self.assertEqual(row["ndcg_at_10"], 1)

    def test_reciprocal_rank_tie_at_the_registered_constant(self):
        # 1/72 + 1/88 = 1/66 + 1/99. At 61 the first sum wins.
        x, y = ([f"{letter}{i}" for i in range(40)] for letter in "xy")
        x[11], y[27] = "b", "b"
        x[5], y[38] = "a", "a"
        self.assertEqual(fuse([x, y], 60)[:2], ["a", "b"])

    def test_sum_before_division(self):
        values = [1.0, 2**-53, 2**-1074]
        self.assertEqual(
            means([{"x": v} for v in values])["x"]["mean"],
            1.0000000000000002 / 3,
        )
        # The small gain survives cancellation in both sums.
        gains = dict(zip("abc", [1, 1e-14, -1], strict=True))
        out = family_bootstrap(gains, dict.fromkeys(gains, "f"))
        self.assertEqual(out["delta"], 1e-14 / 3)
        self.assertEqual(out["interval_95"], [1e-14 / 3] * 2)

    def test_sorted_keys_tails_and_interval_positions(self):
        # In key order a,b,c, each family has one question.
        # 250 samples at -1, 9500 at 0, 250 at 1.
        sample = np.repeat(np.arange(3), [250, 9500, 250])
        with patch(
            "embedding.metrics.draws",
            return_value=np.tile(sample[:, None], (1, 3)),
        ):
            result = family_bootstrap(
                {"c": 1, "a": -1, "b": 0}, dict(zip("abc", "xyz", strict=True))
            )
        self.assertEqual(result["interval_95"], [0, 0])
        self.assertEqual(result["p"], 1)
        loss = family_bootstrap({"a": -1}, {"a": "x"})
        self.assertEqual(loss["p"], 2 / 10_001)
