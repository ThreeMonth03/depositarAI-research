"""Check lexical and semantic boundaries on invented strings."""

import unittest
from unittest.mock import Mock

import numpy as np

from embedding.dedup import Lexical, overlaps


class OverlapTests(unittest.TestCase):
    def test_four_characters_and_exact_ratio(self):
        # The two trigrams of abcd are both among the four of abcdef.
        self.assertTrue(Lexical(["abcdef"], 0.5).matches("abcd"))

    def test_only_remaining_rows_are_encoded(self):
        vectors = {"a": [1, 0], "b": [0, 1], "c": [0.5, 0.5], "d": [0, 0]}
        encode = Mock(
            side_effect=lambda texts: np.array([vectors[t] for t in texts])
        )
        self.assertEqual(
            overlaps(["a"], ["a", "b"], encode, 0.8, 0.5, check=lambda: None),
            {"a"},
        )
        encode.assert_not_called()
        self.assertEqual(
            overlaps(
                ["a", "c", "d"],
                ["a", "b"],
                encode,
                0.8,
                0.5,
                check=lambda: None,
            ),
            {"a", "c"},
        )
        self.assertEqual(encode.call_args.args[0], ["c", "d"])
