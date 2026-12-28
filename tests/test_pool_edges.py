"""Boundary checks for the blind pool."""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from embedding import pool


class PacketTests(unittest.TestCase):
    def test_exact_size_and_rounding(self):
        new = [("a", str(i)) for i in range(40)] + [
            ("b", str(i)) for i in range(20)
        ]
        with (
            patch.object(pool, "new_pairs", return_value=new),
            patch.object(
                pool, "question_texts", return_value={"a": "A", "b": "B"}
            ),
            patch.object(pool, "draw_known", return_value=[]) as draw,
        ):
            packets, codes, _ = pool.build_pool(
                None, None, None, random.Random(1)
            )
            self.assertEqual(len(packets), 1)
            self.assertEqual(len(codes), 60)
            self.assertTrue(all(len(k) == 8 for k in codes))
            # A short first code must still have eight hex digits.
            rng = random.Random(1)
            with patch.object(
                rng, "sample", side_effect=[list(range(16)), ["a"]]
            ):
                with patch.object(pool, "new_pairs", return_value=new[:16]):
                    _, codes, _ = pool.build_pool(None, None, None, rng)
            self.assertEqual(draw.call_args.args[1], 2)
            self.assertIn("00000000", codes)

    def test_odd_count_and_size_check(self):
        known = SimpleNamespace(
            keys=["k"], grades={"k": {"a": 1, "b": 1, "c": 0, "d": 0}}
        )
        drawn = pool.draw_known(known, 3, set(), random.Random(1))
        self.assertEqual(sum(known.grades[k][d] for k, d in drawn), 1)
        with (
            patch.object(
                pool,
                "found_datasets",
                return_value=[set(range(10)), set(range(2))],
            ),
            patch.object(pool, "draw_known") as draw,
            patch("builtins.print"),
        ):
            pool.check_size(None, None, known, 3)
            self.assertEqual(draw.call_args.args[1], 3)

    def test_card_limits(self):
        record = {
            "title": "T",
            "notes": "x" * 1500,
            "tags": [],
            "resources": [],
        }
        self.assertEqual(pool.card(record)["description"], record["notes"])
        self.assertEqual(pool.place("x" * 201), "x" * 200)
        self.assertEqual(
            pool.place('{"coordinates":[1,2]}'),
            "lon 1.000..1.000 lat 2.000..2.000",
        )
