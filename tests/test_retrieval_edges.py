"""Keep the source's positives, hard negatives and quotas distinct."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from embedding import retrieval


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(retrieval, "product_window"))

    def test_miracl_first_copy_and_overlap(self):
        topics, grades, docs = (self.root / k for k in "tgd")
        topics.write_text("q\tRain\n")
        grades.write_text("q 0 a 1\nq 0 a 0\nq 0 b 0\nq 0 c 0\n")
        rows = [
            {"docid": k, "title": "Sky", "text": v}
            for k, v in zip("abc", ["One", "one!", "Two"], strict=True)
        ]
        docs.write_text(
            json.dumps(
                {
                    "positive_passages": rows,
                    "negative_passages": [{**rows[0], "text": "Other"}],
                }
            )
        )
        (row,) = retrieval.miracl_pairs(
            (topics, grades, docs), "zh", str.upper
        )
        self.assertEqual(row["document"]["text"], "ONE")
        self.assertEqual(row["document"]["family"], "SKY")
        self.assertEqual(row["negatives"][0]["id"], "c")
        message = "q 0 a 1\nq 0 a 0\nq 0 c 0\n"
        grades.write_text(message)
        (row,) = retrieval.miracl_pairs(
            (topics, grades, docs), "en", str.upper
        )
        self.assertEqual(row["negatives"][0]["id"], "c")

    def test_span_answers_and_cut(self):
        self.assertTrue(
            retrieval.contains_answer("A Delta", {" delta ", " sea "}, "en")
        )
        path = self.root / "span"
        path.write_text(json.dumps({"version": "2", "data": []}))
        with self.assertRaisesRegex(ValueError, "1.1"):
            list(retrieval.span_articles(path, "squad"))
        q = {"id": "q", "question": "river", "answers": [{"text": "x"}]}
        other = [
            {"id": k, "context": v, "qas": []}
            for k, v in zip("ab", ["river river x", "river"], strict=True)
        ]
        for size in (1399, 1400):
            gold = {"id": "g", "context": "z" * (size - 1) + " x", "qas": [q]}
            data = [
                {"title": key, "paragraphs": [item]}
                for key, item in zip("ABC", [gold, *other], strict=True)
            ]
            path.write_text(json.dumps({"version": "1.1", "data": data}))
            rows = retrieval.span_pairs(path, "squad", 1)
            self.assertEqual(
                [r["negatives"][0]["id"] for r in rows],
                ["b"] if size == 1399 else [],
            )

    def test_training_labels_and_candidates(self):
        archive = Mock()
        archive.open.return_value = io.BytesIO(
            b"query-id\tcorpus-id\tscore\nq\ta\t1\nq\tb\t0\n"
        )
        self.assertEqual(retrieval.train_qrels(archive, "train"), {"q": {"a"}})
        db = Mock()
        db.execute.return_value.fetchone.return_value = (50000,)
        self.assertEqual(
            retrieval.search_terms(db, "a b c d e f g"),
            '"a" OR "b" OR "c" OR "d" OR "e" OR "f"',
        )
        db.execute.return_value = [
            ("a", "x", "u"),
            ("b", "t", "v"),
            ("c", "y", "w"),
            ("d", "z", "v"),
        ]
        with patch.object(retrieval, "search_terms", return_value="x"):
            neg = retrieval.beir_negative(
                db, "q", {"a"}, [{"title": "T", "text": "W"}]
            )
        self.assertEqual(neg["id"], "d")
        db.execute.return_value = [("a", "x", "u"), ("d", "z", "v")]
        with patch.object(retrieval, "search_terms", return_value="x"):
            self.assertEqual(
                retrieval.beir_negative(db, "q", {"a"}, [])["id"], "d"
            )

    def test_unique_queries_and_pairs(self):
        rows = [
            {"query": q, "document": {"text": t}}
            for q, t in (("aa", "x"), ("AA", "X"), ("aa", "y"), ("bb", "z"))
        ]
        self.assertEqual(retrieval.unique_pairs(rows, 3), [rows[0], rows[3]])
        self.assertEqual(
            retrieval.unique_pairs(rows, 3, extra_positives=True),
            [rows[0], rows[3], rows[2]],
        )
        self.assertEqual(
            retrieval.unique_pairs(rows[:3], 2, extra_positives=True),
            [rows[0], rows[2]],
        )

        extra = {"query": "aa", "document": {"text": "z"}}
        self.assertEqual(
            retrieval.unique_pairs(
                [*rows[:3], extra], 2, extra_positives=True
            ),
            [rows[0], rows[2]],
        )
