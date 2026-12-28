"""Check keyword matches when only filenames carry the term."""

import unittest

from embedding.bm25 import BM25


class FieldTests(unittest.TestCase):
    def test_resources_and_ties(self):
        records = [{"id": k, "resources": [{"name": "rain"}]} for k in "ba"]
        index = BM25(
            records, {"fields": {"resources": 1}, "k1": 1.2, "b": 0.75}
        )
        self.assertEqual(index.matches("rain"), ["a", "b"])
