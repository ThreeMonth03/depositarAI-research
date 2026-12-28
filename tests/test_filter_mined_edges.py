"""Check exact title matches and the blind key's row identity."""

import json
import tempfile
import unittest
from pathlib import Path

from embedding.artifacts import write_jsonl
from embedding.filter_mined import bad_positive_rows, filter_negatives


class FilterTests(unittest.TestCase):
    def test_equal_tokens_are_covered(self):
        pair = {
            "query_kind": "title",
            "query": "Rain",
            "negatives": [{"title": "rain"}],
        }
        self.assertEqual(filter_negatives(pair)["negatives"], [])

    def test_wrong_source_and_boolean_index(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        key, review = root / "key", root / "review"
        review.write_text(json.dumps({"agreed_bad_positive": ["x"]}))
        for index, source in ((False, "a"), (0, "b")):
            write_jsonl(key, [{"id": "x", "row": index, "source": source}])
            with self.assertRaises(ValueError):
                bad_positive_rows([{"source": "a"}], key, review)
