"""Check which questions, texts and results reach each score."""

import json
import unittest
from unittest.mock import Mock

import numpy as np

from embedding import score
from embedding.artifacts import sha256, write_jsonl
from embedding.inputs import digest, document_texts
from tests import test_score


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_score.ProgramTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.folder = self.fixture.folder

    def test_bad_grades_and_incomplete_rankings_stop(self):
        path = self.folder / "grades.qrels"
        for text in ("q1/1 0 a 3", "q1/1 0 a 1\nq1/1 0 a 2"):
            self.fixture.write(path.name, text)
            with self.assertRaisesRegex(ValueError, "grade"):
                score.load_grades(path, [{"key": "q1/1"}], ["a"])
        for rows in ([{"x": []}], [{"x": []}, {"x": [], "y": []}]):
            write_jsonl(
                path, [{"key": k, "ranks": r} for k, r in enumerate(rows)]
            )
            with self.assertRaises(ValueError):
                score.load_rankings(path, [0, 1])

    def test_vector_count_and_batch(self):
        path = self.folder / "base-queries.npy"
        np.save(path, np.eye(3))
        self.fixture.write(
            "base-queries.receipt.jsonl",
            {
                "inputs_sha256": digest(["a", "b"]),
                "vectors_sha256": sha256(path),
            },
        )
        with self.assertRaisesRegex(ValueError, "unit vector"):
            score.load_vectors(path, ["a", "b"])
        self.fixture.arm(
            "base", "base", np.eye(3), np.eye(3)[:2], format="q8_0", batch=0
        )
        with self.assertRaisesRegex(ValueError, "batch size"):
            self.fixture.run_score()

    def test_both_prompts_reach_the_receipts(self):
        template = "D {title} {text}"
        self.fixture.arm(
            "base", "base", np.eye(3), np.eye(3)[:2], prompt="Q {query}"
        )
        self.fixture.arms["base"].append(f'document_prompt = "{template}"')
        name = "base-documents.receipt.jsonl"
        receipt = json.loads((self.folder / name).read_text())
        receipt["inputs_sha256"] = digest(
            document_texts(self.fixture.corpus, template)[0]
        )
        self.fixture.write(name, receipt)
        self.assertEqual(self.fixture.run_score()[0], 0)

    def test_names_and_recipes_are_reserved(self):
        for name, recipe in (("bm25", "new"), ("x", "bm25")):
            with self.assertRaisesRegex(ValueError, "taken"):
                score.rank_all(
                    Mock(settings={"fusion": {}}),
                    [{"name": name, "recipe": recipe}],
                )

    def test_language_uses_vectors_and_counts_cover_both_lists(self):
        q = score.QuestionSet.__new__(score.QuestionSet)
        q.keys = ["a"]
        q.questions = [
            {"key": "a", "language": "en", "family": "f", "targets": {"x"}}
        ]
        q.grades = {"a": {"x": 2}}
        q.undecidable = {"a": {"y"}}
        q.summary = {}
        systems = {"bm25": [["x"]], "m": [["x"]], "m+bm25": [["y", "x"]]}
        arm = score.score(q, [], systems, {"m": {"recipe": "m"}})["arms"]["m"]
        self.assertEqual(arm["languages"]["en"]["ndcg_at_10"]["mean"], 1)
        self.assertEqual(arm["undecidable_top10"], 1)
        self.assertEqual(arm["undecidable"], {"vector": 0, "fused": 1})

    def test_paired_seeds_and_families(self):
        q = score.QuestionSet.__new__(score.QuestionSet)
        q.keys = ["a", "b"]
        q.questions = [{"key": k, "family": "f"} for k in q.keys]

        def seed(x):
            return [{"ndcg_at_10": x}, {"ndcg_at_10": 0}]

        result = q.compare([seed(0)], [seed(1), seed(1e-16), seed(1e-16)])
        self.assertEqual(result["families"], 1)
        self.assertEqual(result["delta"], 1.0000000000000002 / 6)

    def test_tenth_graded_result_stays(self):
        q = score.QuestionSet.__new__(score.QuestionSet)
        q.keys = ["a"]
        q.grades = {"a": dict.fromkeys(range(9), 0)}
        q.undecidable = {}
        # An open ranking in descriptive mode still keeps the first ten.
        self.assertEqual(q.decided([list(range(11))]), ([list(range(10))], 0))
        q.undecidable = {"a": {0}}
        q.grades["a"][10] = 1
        self.assertEqual(
            q.decided([list(range(11))]), ([list(range(1, 11))], 0)
        )

    def test_public_topics_have_no_target_and_keep_grade_zero(self):
        self.fixture.register("public")
        for q in self.fixture.questions:
            q["turns"][0]["expected"]["datasets"] = []
        self.fixture.write_questions("public")
        _, result, _ = self.fixture.run_score(
            "--rankings", str(self.fixture.rankings)
        )
        self.assertEqual(result["set"]["questions_without_grade_2_target"], 0)
        ranks = score.load_rankings(self.fixture.rankings, ["q1/1", "q2/1"])
        self.assertEqual(ranks["base"], [["b", "a", "c"], ["a", "b"]])
        self.assertEqual(ranks["bm25"], [["a", "b", "c"], ["a", "b"]])
