"""Check the metrics, both rankers and the scoring program."""

import contextlib
import io
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from embedding import score
from embedding.artifacts import jsonl, sha256
from embedding.bm25 import BM25, records, tokens
from embedding.inputs import digest, document_texts, query_texts
from embedding.metrics import (
    family_bootstrap,
    fuse,
    means,
    question_metrics,
    rank,
)

SETTINGS = """
[bm25]
k1 = 1.2
b = 0.75
fields = { title = 3.0, notes = 1.0, tags = 2.0, resources = 1.5 }
[fusion]
depth = 50
constant = 60
weights = [1.0, 1.0]
"""


class MetricTests(unittest.TestCase):
    def test_values_worked_out_by_hand(self):
        ranking = ["x", "b", "y", "a", *map(str, range(20)), "c"]
        grades = {"a": 2, "b": 1, "c": 2, "x": 0}
        result = question_metrics(ranking, grades, {"a", "b"})
        gain = 1 / math.log2(3) + 3 / math.log2(5)
        ideal = 3 / math.log2(2) + 3 / math.log2(3) + 1 / math.log2(4)
        self.assertAlmostEqual(result["ndcg_at_10"], gain / ideal)
        self.assertEqual(result["mrr_at_10"], 1 / 2)
        self.assertEqual(result["success_at_10"], 1)
        self.assertAlmostEqual(result["recall_at_20"], 2 / 3)
        self.assertEqual(result["recall_at_50"], 1)

    def test_only_the_first_ten_count(self):
        ranking = [*map(str, range(10)), "a"]
        result = question_metrics(ranking, {"a": 2}, {"a"})
        for metric in ("ndcg_at_10", "mrr_at_10", "success_at_10"):
            self.assertEqual(result[metric], 0)
        self.assertEqual(result["recall_at_20"], 1)

    def test_questions_without_an_answer_are_left_out_of_the_mean(self):
        nothing = question_metrics(["a"], {"a": 0}, set())
        self.assertEqual(set(nothing.values()), {None})
        summary = means([nothing, question_metrics(["a"], {"a": 1}, set())])
        self.assertEqual(summary["ndcg_at_10"], {"n": 1, "mean": 1})
        self.assertEqual(summary["success_at_10"], {"n": 0, "mean": None})

    def test_a_target_below_grade_2_counts_as_not_found(self):
        for grades in ({"a": 1}, {"a": 0, "b": 2}, {}):
            result = question_metrics(["a", "b"], grades, {"a"})
            self.assertEqual(result["success_at_10"], 0)


class RankTests(unittest.TestCase):
    def test_a_dataset_counts_with_its_best_text_not_with_all(self):
        documents = np.array([[0.6, 0.8], [0.6, -0.8], [0.8, 0.6]])
        ranking = rank(["a", "b"], [[0, 1], [2]], documents, np.eye(1, 2))
        self.assertEqual(ranking, [["b", "a"]])

    def test_many_equal_scores_follow_the_id(self):
        ids = [f"{i:03}" for i in range(200)]
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]])
        offsets = [[i % 2] for i in range(200)]
        (ranking,) = rank(ids, offsets, vectors, vectors[:1])
        self.assertEqual(ranking, ids[::2] + ids[1::2])

    def test_best_text_counts_and_ties_follow_the_id(self):
        documents = np.array([[1, 0], [0, 1], [0.6, 0.8]])
        queries = np.array([[1, 0], [0, 1.0]])
        offsets = [[2], [1, 0], [0]]
        self.assertEqual(
            rank(["a", "b", "c"], offsets, documents, queries),
            [["b", "c", "a"], ["b", "a", "c"]],
        )
        with self.assertRaisesRegex(ValueError, "sorted"):
            rank(["b", "a", "c"], offsets, documents, queries)

    def test_fusion_adds_reciprocal_ranks(self):
        settings = {"depth": 2, "constant": 60, "weights": [1, 2]}
        # b: 1/62 + 2/61, a: 1/61, d: 2/62. Rank 3 is below the depth.
        fused = fuse((["a", "b", "c"], ["b", "d", "a"]), settings)
        self.assertEqual(fused, ["b", "d", "a"])
        # 1/5 + 1/5 is more than 1/4 + 1/7. With 2 as constant, it's a tie.
        small = {"depth": 4, "constant": 3, "weights": [1, 1]}
        fused = fuse((["a", "b"], ["x", "b", "y", "a"]), small)
        self.assertEqual(fused[:2], ["b", "a"])
        equal = {**settings, "weights": [1, 1]}
        self.assertEqual(fuse((["b", "a"], ["a", "b"]), equal), ["a", "b"])


class KeywordTests(unittest.TestCase):
    def test_tokens(self):
        self.assertEqual(
            list(tokens("臺北市 PM2.5 ＡＢ-7 水")),
            ["臺北", "北市", "pm2", "5", "ab", "7"],
        )

    def test_score_equals_the_written_out_formula(self):
        catalog = [
            {"id": "a", "title": "rain rain map", "tags": []},
            {"id": "b", "title": "wind", "tags": ["rain", "sea"]},
            {"id": "c", "title": "sea", "tags": []},
        ]
        fields = {"title": 3.0, "tags": 2.0}
        index = BM25(catalog, {"k1": 1.2, "b": 0.75, "fields": fields})
        idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
        title = idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / (5 / 3)))
        tag = idf * 1 * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 2 / (2 / 3)))
        scores = dict(index.postings["rain"])
        self.assertAlmostEqual(scores["a"], 3 * title)
        self.assertAlmostEqual(scores["b"], 2 * tag)
        self.assertEqual(index.rank("Rain rain?"), ["a", "b"])
        self.assertEqual(index.rank("snow"), [])
        # A repeated word counts once. Otherwise "a" would come first.
        self.assertEqual(index.rank("rain rain sea"), ["c", "a", "b"])

    def test_a_dataset_without_a_record_uses_its_text(self):
        corpus = {
            "datasets": [
                {"id": "a", "title": "A", "chunks": [1, 0]},
                {"id": "b", "title": "B", "chunks": [0]},
            ],
            "unique_chunks": ["second", "first"],
        }
        known = {"id": "b", "title": "Known"}
        added, record = records(corpus, [known])
        self.assertEqual(added["notes"], "first\nsecond")
        self.assertEqual((added["tags"], added["resources"]), ([], []))
        self.assertEqual(record, known)


class BootstrapTests(unittest.TestCase):
    def test_equals_a_plain_resampling_of_families(self):
        rng = random.Random(3)
        differences = {f"{i:02}": rng.gauss(0.1, 0.3) for i in range(40)}
        families = {key: str(int(key) % 7) for key in differences}
        groups = [
            [v for k, v in differences.items() if families[k] == str(family)]
            for family in range(7)
        ]
        rng = random.Random(499)
        drawn = []
        for _ in range(10_000):
            values = [v for group in rng.choices(groups, k=7) for v in group]
            drawn.append(sum(values) / len(values))
        drawn.sort()
        result = family_bootstrap(differences, families)
        self.assertAlmostEqual(result["delta"], sum(differences.values()) / 40)
        for got, expected in zip(
            result["interval_95"], (drawn[250], drawn[9749]), strict=True
        ):
            self.assertAlmostEqual(got, expected)
        below = sum(value <= 0 for value in drawn)
        self.assertAlmostEqual(result["p"], 2 * (below + 1) / 10_001)

    def test_one_family_gives_no_spread(self):
        result = family_bootstrap({"a": 0.5, "b": 0.1}, {"a": "f", "b": "f"})
        self.assertEqual(result["families"], 1)
        for bound in result["interval_95"]:
            self.assertAlmostEqual(bound, 0.3)


class ProgramTests(unittest.TestCase):
    """Score three datasets, two questions and two seeds of one recipe."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.corpus = {
            "datasets": [
                {"id": "a", "title": "Rain", "chunks": [0]},
                {"id": "b", "title": "Wind", "chunks": [1]},
                {"id": "c", "title": "Snow", "chunks": [2]},
            ],
            "unique_chunks": ["rain data", "wind data", "snow data"],
        }
        self.questions = [
            self.question("q1", "rain", "en", "a"),
            self.question("q2", "風", "zh", "b"),
        ]
        self.write("corpus.json", self.corpus)
        self.write("metadata.json", [])
        self.write("questions.json", {"cases": self.questions})
        self.write(
            "undecidable.json", {"turns": {"q2/1": {"undecidable": ["c"]}}}
        )
        self.write("settings.toml", SETTINGS)
        self.write(
            "grades.qrels",
            "q1/1 0 a 2\nq1/1 0 b 0\nq1/1 0 c 0\nq2/1 0 a 0\nq2/1 0 b 2\n",
        )
        axes = np.eye(3, dtype=np.float32)
        self.arm("base", "base", axes, axes[[1, 0]])
        self.arm("s1", "new", axes, axes[[0, 1]])
        self.arm("s2", "new", axes, axes[[0, 0]])

    @staticmethod
    def question(key, text, language, target):
        turn = {
            "turn": 1,
            "query": text,
            "expected": {
                "behavior": "search",
                "datasets": [{"dataset_id": target, "role": "anchor"}],
            },
        }
        return {
            "case_id": key,
            "family_id": key,
            "language": language,
            "turns": [turn],
        }

    def write(self, name, value):
        path = self.folder / name
        text = value if isinstance(value, str) else json.dumps(value)
        path.write_text(text, encoding="utf-8")
        path.chmod(0o600)

    def arm(self, name, recipe, documents, queries, **receipt):
        texts = {
            "documents": document_texts(self.corpus)[0],
            "queries": query_texts([{"text": "rain"}, {"text": "風"}]),
        }
        for kind, vectors in (("documents", documents), ("queries", queries)):
            path = self.folder / f"{name}-{kind}.npy"
            np.save(path, vectors)
            record = {
                "inputs_sha256": digest(texts[kind]),
                "vectors_sha256": sha256(path),
                "weights_sha256": name,
                "tokenizer_sha256": "t",
                "format": "fp32",
                "batch": 32,
                **receipt,
            }
            self.write(f"{name}-{kind}.receipt.jsonl", record)
        self.recipes = {**getattr(self, "recipes", {}), name: recipe}

    def run_score(self, *options, **extra):
        lines = [
            "[set]",
            'name = "fixture"',
            'questions = "questions.json"',
            'qrels = "grades.qrels"',
            'undecidable = "undecidable.json"',
            'corpus = "corpus.json"',
            'metadata = "metadata.json"',
            'settings = "settings.toml"',
            'baseline = "base"',
            *(f"{key} = {value}" for key, value in extra.items()),
        ]
        for name, recipe in self.recipes.items():
            lines += [
                "[[arm]]",
                f'name = "{name}"',
                f'recipe = "{recipe}"',
                f'documents = "{name}-documents.npy"',
                f'queries = "{name}-queries.npy"',
            ]
        self.write("arms.toml", "\n".join(lines))
        output = self.folder / "out.json"
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            status = score.main(
                [str(self.folder / "arms.toml"), str(output), *options]
            )
        result = json.loads(output.read_text()) if output.exists() else None
        return status, result, errors.getvalue()

    def test_scores_seeds_and_comparisons(self):
        status, result, _ = self.run_score("--require-grades")
        self.assertEqual(status, 0)
        second = 1 / math.log2(3)
        arms = result["arms"]
        self.assertAlmostEqual(
            arms["base"]["vector"]["ndcg_at_10"]["mean"], second
        )
        self.assertEqual(arms["s1"]["vector"]["ndcg_at_10"]["mean"], 1)
        self.assertEqual(
            arms["s2"]["languages"]["en"]["ndcg_at_10"], {"n": 1, "mean": 1}
        )
        self.assertAlmostEqual(
            arms["s2"]["languages"]["zh"]["ndcg_at_10"]["mean"], second
        )
        (comparison,) = result["comparisons"]
        # q1 gains 1 - second with both seeds, q2 with one of the two.
        self.assertAlmostEqual(comparison["delta"], 0.75 * (1 - second))
        self.assertEqual((comparison["a"], comparison["b"]), ("base", "new"))
        self.assertEqual(comparison["families"], 2)
        self.assertEqual(result["set"]["questions_without_grade_2_target"], 0)
        self.assertEqual(arms["s1"]["undecidable_top10"], 1)
        # BM25 finds "rain" in q1 and nothing for one Han character in q2.
        self.assertEqual(result["bm25"]["ndcg_at_10"]["mean"], 0.5)

    def test_missing_grade_stops_the_strict_mode_but_not_the_search(self):
        self.write("grades.qrels", "q1/1 0 a 2\nq2/1 0 b 2\n")
        rankings = self.folder / "rankings.jsonl"
        options = ("--rankings", str(rankings))
        status, result, errors = self.run_score("--require-grades", *options)
        self.assertEqual((status, result), (3, None))
        missing = json.loads(errors)["ungraded_top10"]
        self.assertEqual(missing, {"base": 3, "s1": 3, "s2": 3})
        first, _ = jsonl(rankings)
        self.assertEqual(first["ranks"]["s1"], ["a", "b", "c"])
        self.assertEqual(first["ranks"]["bm25"], ["a"])
        self.assertEqual(first["ranks"]["base+bm25"], ["a", "b", "c"])
        status, result, _ = self.run_score()
        self.assertEqual(status, 0)
        self.assertEqual(result["arms"]["s1"]["ungraded_top10"], 3)

    def test_repeats_the_comparison_without_undecidable_results(self):
        # In q2, "new" ranks c, b, a and "base" ranks a, b, c. Nobody could
        # decide on c. Without it, the relevant b is first only for "new".
        axes = np.eye(3, dtype=np.float32)
        self.recipes = {}
        self.arm("base", "base", axes, axes[[0, 0]])
        mixed = np.array([[1, 0, 0], [0, 0.6, 0.8]], dtype=np.float32)
        self.arm("s1", "new", axes, mixed)
        _, result, _ = self.run_score()
        (comparison,) = result["comparisons"]
        self.assertEqual(comparison["delta"], 0)
        self.assertAlmostEqual(
            comparison["decided"]["delta"], (1 - 1 / math.log2(3)) / 2
        )
        self.assertEqual(
            result["set"]["sha256"]["undecidable"],
            sha256(self.folder / "undecidable.json"),
        )

    def test_counts_the_questions_where_no_system_can_succeed(self):
        self.write("grades.qrels", "q1/1 0 a 2\nq2/1 0 b 1\n")
        _, result, _ = self.run_score()
        self.assertEqual(result["set"]["questions_without_grade_2_target"], 1)
        self.assertEqual(
            result["arms"]["s1"]["vector"]["success_at_10"],
            {"n": 2, "mean": 0.5},
        )

    def test_public_check_ranks_only_graded_datasets(self):
        self.write("grades.qrels", "q1/1 0 a 2\nq1/1 0 c 0\nq2/1 0 b 2\n")
        _, result, _ = self.run_score(graded_only="true")
        self.assertEqual(result["arms"]["base"]["ungraded_top10"], 0)
        self.assertEqual(
            result["arms"]["base"]["vector"]["ndcg_at_10"]["mean"], 1
        )

    def test_refuses_vectors_that_do_not_belong(self):
        axes = np.eye(3, dtype=np.float32)
        cases = (
            ("other texts", {"inputs_sha256": "0"}, axes),
            ("receipt", {"vectors_sha256": "0"}, axes),
            ("unit vector", {}, 2 * axes),
            ("batch size 1", {"format": "q8_0"}, axes),
            ("number formats", {"format": "q8_0", "batch": 1}, axes),
        )
        for reason, receipt, documents in cases:
            self.arm("s1", "new", documents, axes[[0, 1]], **receipt)
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, reason),
            ):
                self.run_score()

    def test_refuses_documents_and_queries_of_two_models(self):
        path = self.folder / "s1-queries.receipt.jsonl"
        (receipt,) = jsonl(path)
        self.write(path.name, {**receipt, "weights_sha256": "other"})
        with self.assertRaisesRegex(ValueError, "mixes two models"):
            self.run_score()


if __name__ == "__main__":
    unittest.main()
