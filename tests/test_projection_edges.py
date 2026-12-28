"""Check the texts that a negative alone contributes."""

import unittest
from unittest.mock import patch

from embedding import projection
from embedding.projection import pair_texts
from embedding.prompts import document_prompt, query_prompt


class TextTests(unittest.TestCase):
    def test_negative_without_a_positive(self):
        a, b = ({"title": k, "text": "text"} for k in "ab")
        row = {"query": "rain", "document": a, "negatives": [b]}
        self.assertEqual(
            pair_texts([row, row]),
            ([query_prompt("rain")], [document_prompt(a), document_prompt(b)]),
        )

    def test_registered_seed_reaches_the_trainer(self):
        with (
            patch("torch.manual_seed") as seed,
            patch.object(projection, "fit"),
            patch.object(projection, "Projection"),
        ):
            projection.train([], {}, {}, {"seed": 1}, None)
        seed.assert_called_once_with(1)
