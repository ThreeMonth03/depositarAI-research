"""Check the metrics, both rankers and the scoring program."""

import contextlib
import io
import json
import math
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from embedding import score
from embedding.artifacts import jsonl, private_directory, sha256
from embedding.bm25 import BM25, records, tokens
from embedding.holm import correct
from embedding.inputs import digest, document_texts, query_texts
from embedding.metrics import (
    family_bootstrap,
    fuse,
    holm,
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

    def test_the_ideal_ranking_includes_what_was_not_found(self):
        result = question_metrics(["b"], {"a": 2, "b": 1}, {"a"})
        ideal = 3 + 1 / math.log2(3)
        self.assertAlmostEqual(result["ndcg_at_10"], 1 / ideal)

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
        # b: 1/62 + 1/61, a: 1/61, d: 1/62. Rank 3 is below the depth.
        fused = fuse((["a", "b", "c"], ["b", "d", "a"]), 2, 60)
        self.assertEqual(fused, ["b", "a", "d"])
        self.assertEqual(fuse((["b", "a"], ["a", "b"]), 2, 60), ["a", "b"])

    def test_the_constant_of_the_fusion_matters(self):
        rankings = ["a", "c", "d", "e", "b"], ["v", "w", "x", "y", "b"]
        # 1/3 is more than 1/7 + 1/7, but 1/61 is less than 1/65 + 1/65.
        self.assertEqual(fuse(rankings, 5, 2)[0], "a")
        self.assertEqual(fuse(rankings, 5, 60)[0], "b")

    def test_equal_sums_of_the_fusion_are_ties(self):
        first, second = ([f"{x}{i:02}" for i in range(40)] for x in "xy")
        # 1/72 + 1/88 = 1/66 + 1/99, but not with floating-point numbers.
        first[11], second[27] = "a", "a"
        first[5], second[38] = "b", "b"
        fused = fuse((first, second), 50, 60)
        self.assertEqual(fused[:2], ["a", "b"])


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
        self.assertEqual(index.matches("Rain rain?"), ["a", "b"])
        self.assertEqual(index.matches("snow"), [])
        # A repeated word counts once. Otherwise "a" would come first.
        self.assertEqual(index.matches("rain rain sea"), ["c", "a", "b"])
        # The full ranking adds the datasets without a match by their ID.
        self.assertEqual(index.rank("wind"), ["b", "a", "c"])
        self.assertEqual(index.rank("かな"), ["a", "b", "c"])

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

    def test_no_scored_question_gives_no_difference(self):
        result = family_bootstrap({}, {})
        self.assertEqual((result["n"], result["families"]), (0, 0))
        self.assertEqual(
            (result["delta"], result["interval_95"], result["p"]),
            (None, None, None),
        )

    def test_one_family_gives_no_spread(self):
        result = family_bootstrap({"a": 0.5, "b": 0.1}, {"a": "f", "b": "f"})
        self.assertEqual(result["families"], 1)
        for bound in result["interval_95"]:
            self.assertAlmostEqual(bound, 0.3)


class CorrectionTests(unittest.TestCase):
    def test_values_worked_out_by_hand(self):
        for raw, expected in (
            ([0.03, 0.04], [0.06, 0.06]),
            ([0.04, 0.01, 0.03], [0.06, 0.03, 0.06]),
            ([0.6, 0.001], [0.6, 0.002]),
            ([0.7, 0.8], [1, 1]),
        ):
            np.testing.assert_allclose(holm(raw), expected)

    @staticmethod
    def result(name, *tests):
        fields = {"n": 9, "families": 3, "delta": 0.1, "interval_95": [0, 1]}
        comparisons = [
            {"a": "base", "b": b, "group": group, "p": p, **fields}
            for b, group, p in tests
        ]
        return {
            "set": {"name": name},
            "descriptive": False,
            "comparisons": comparisons,
        }

    def test_a_group_spans_several_sets(self):
        dev = self.result(
            "dev", ("new", "baselines", 0.03), ("final", None, 0.001)
        )
        public = self.result(
            "public", ("new", "baselines", 0.04), ("192", "ablations", 0.05)
        )
        self.assertEqual(
            [
                (line["set"], line["b"], line["tests"], line["p_holm"])
                for line in correct([dev, public])
            ],
            [
                ("dev", "new", 2, 0.06),
                ("public", "new", 2, 0.06),
                ("public", "192", 1, 0.05),
            ],
        )
        with self.assertRaisesRegex(ValueError, "descriptive"):
            list(correct([{**dev, "descriptive": True}]))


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
        self.write_questions("dev")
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

    def write_questions(self, split):
        self.write("questions.json", {"split": split, "cases": self.questions})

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

    def run_score(self, *options, groups=(), **extra):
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
        lines += ["[groups]", *groups]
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
        status, result, _ = self.run_score()
        self.assertEqual(status, 0)
        self.assertFalse(result["descriptive"])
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
        # BM25 finds "rain" in q1. One Han character is no term, so q2 has
        # no match, and b comes second by its ID.
        self.assertAlmostEqual(
            result["bm25"]["vector"]["ndcg_at_10"]["mean"], (1 + second) / 2
        )

    def test_a_missing_grade_stops_the_scoring(self):
        self.write("grades.qrels", "q1/1 0 a 2\nq2/1 0 b 2\n")
        rankings = self.folder / "rankings.jsonl"
        status, result, errors = self.run_score("--rankings", str(rankings))
        self.assertEqual((status, result), (3, None))
        missing = json.loads(errors)["ungraded_top10"]
        systems = ("base", "s1", "s2")
        self.assertEqual(
            missing,
            dict.fromkeys(
                ["bm25", *systems, *(f"{name}+bm25" for name in systems)], 3
            ),
        )
        first, _ = jsonl(rankings)
        self.assertEqual(first["ranks"]["s1"], ["a", "b", "c"])
        self.assertEqual(first["ranks"]["bm25"], ["a", "b", "c"])
        self.assertEqual(first["ranks"]["base+bm25"], ["a", "b", "c"])
        status, result, _ = self.run_score("--allow-ungraded")
        self.assertEqual(status, 0)
        self.assertTrue(result["descriptive"])
        self.assertEqual(result["arms"]["s1"]["ungraded_top10"], 3)

    def test_a_set_without_a_relevant_result_has_no_difference(self):
        keys = "q1/1", "q2/1"
        grades = [f"{key} 0 {d} 0\n" for key in keys for d in "abc"]
        self.write("grades.qrels", "".join(grades[:-1]))
        status, result, _ = self.run_score()
        self.assertEqual(status, 0)
        (comparison,) = result["comparisons"]
        self.assertEqual((comparison["n"], comparison["delta"]), (0, None))

    def test_the_fusion_reads_only_the_matches_of_the_keyword_search(self):
        # In q1, only a matches. If b and c counted too, b would come first
        # for a ranking that starts with b, c, a.
        axes = np.eye(3, dtype=np.float32)
        turned = np.array([[0.1, 0.9, 0.42], [1, 0, 0]], dtype=np.float32)
        turned /= np.linalg.norm(turned, axis=1, keepdims=True)
        self.arm("s1", "new", axes, turned)
        rankings = self.folder / "rankings.jsonl"
        self.run_score("--rankings", str(rankings))
        first, _ = jsonl(rankings)
        self.assertEqual(first["ranks"]["s1"], ["b", "c", "a"])
        self.assertEqual(first["ranks"]["s1+bm25"], ["a", "b", "c"])

    def test_compares_with_keyword_search_and_names_the_groups(self):
        _, result, _ = self.run_score(
            groups=['baselines = [["base", "bm25"], ["base", "new"]]']
        )
        new, bm25 = result["comparisons"]
        self.assertEqual((new["b"], new["group"]), ("new", "baselines"))
        self.assertEqual((bm25["b"], bm25["group"]), ("bm25", "baselines"))
        # The base finds a second in q1. BM25 finds it first.
        self.assertAlmostEqual(bm25["delta"], (1 - 1 / math.log2(3)) / 2)
        self.assertIn("p", bm25)
        self.assertNotIn("p", bm25["fused"])
        self.assertNotIn("p", bm25["decided"])

    def test_a_result_is_graded_or_undecided_but_not_both(self):
        for grade in (0, 2):
            self.write("grades.qrels", f"q1/1 0 a 2\nq2/1 0 c {grade}\n")
            with self.assertRaisesRegex(ValueError, "graded and undecided"):
                self.run_score()

    def test_no_ungraded_result_moves_up_for_an_undecided_one(self):
        chunks = [f"text {i}" for i in range(13)]
        ids = [f"d{i:02}" for i in range(13)]
        self.corpus = {
            "datasets": [
                {"id": key, "title": "", "chunks": [i]}
                for i, key in enumerate(ids)
            ],
            "unique_chunks": chunks,
        }
        self.write("corpus.json", self.corpus)
        self.write(
            "undecidable.json", {"turns": {"q1/1": {"undecidable": ["d00"]}}}
        )
        # In q1, d10 has no grade. The relevant d11 takes the place of d00,
        # so d12 stays below the top ten and isn't counted.
        self.write(
            "grades.qrels",
            "".join(f"q1/1 0 {key} 0\n" for key in ids[1:10])
            + "q1/1 0 d11 1\n"
            + "".join(f"q2/1 0 {key} 0\n" for key in ids),
        )
        steps = np.linspace(0, 1, 13, dtype=np.float32)
        documents = np.stack([np.cos(steps), np.sin(steps)], axis=1)
        self.recipes = {}
        self.arm(
            "base", "base", documents, np.eye(2, dtype=np.float32)[[0, 0]]
        )
        status, result, _ = self.run_score()
        self.assertEqual(status, 0)
        base = result["arms"]["base"]
        self.assertEqual(base["vector"]["ndcg_at_10"]["mean"], 0)
        self.assertAlmostEqual(
            base["decided"]["ndcg_at_10"]["mean"], 1 / math.log2(11)
        )
        self.assertEqual(base["ungraded_skipped"], 1)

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
        _, result, _ = self.run_score("--allow-ungraded")
        self.assertEqual(result["set"]["questions_without_grade_2_target"], 1)
        self.assertEqual(
            result["arms"]["s1"]["vector"]["success_at_10"],
            {"n": 2, "mean": 0.5},
        )

    def test_public_check_ranks_only_graded_datasets(self):
        self.write("grades.qrels", "q1/1 0 a 2\nq1/1 0 c 0\nq2/1 0 b 2\n")
        self.write_questions("public")
        status, result, _ = self.run_score()
        self.assertEqual(status, 0)
        self.assertEqual(
            result["arms"]["base"]["vector"]["ndcg_at_10"]["mean"], 1
        )

    def test_the_old_held_out_set_is_not_scored_here(self):
        self.write_questions("held-out")
        with self.assertRaisesRegex(ValueError, "split held-out"):
            self.run_score()

    def register(self, **changes):
        """Write the files of a test run, with one difference if asked."""
        axes = np.eye(3, dtype=np.float32)
        served = {"format": "q8_0", "batch": 1, **changes.pop("receipt", {})}
        self.arm("base", "base", axes, axes[[1, 0]], **served)
        self.arm("s1", "new", axes, axes[[0, 1]], **served)
        self.arm("s2", "new", axes, axes[[0, 0]], **served)
        self.write_questions("test")
        sets = {
            f"{name}_sha256": sha256(self.folder / file)
            for name, file in (
                ("test", "questions.json"),
                ("catalog", "corpus.json"),
            )
        }
        self.write(
            "settings.toml",
            f"{SETTINGS}[sets]\n"
            + "".join(f'{key} = "{value}"\n' for key, value in sets.items()),
        )
        final = {
            "settings_sha256": sha256(self.folder / "settings.toml"),
            "qrels_sha256": sha256(self.folder / "grades.qrels"),
            "undecidable_sha256": sha256(self.folder / "undecidable.json"),
        } | {key: "0" for key in changes if key != "weights"}
        weights = changes.get("weights", {n: n for n in ("base", "s1", "s2")})
        self.write(
            "final.toml",
            "[final]\n"
            + "".join(f'{key} = "{value}"\n' for key, value in final.items())
            + "[final.weights]\n"
            + "".join(f'{key} = "{v}"\n' for key, v in weights.items()),
        )
        return "--final", str(self.folder / "final.toml")

    def test_the_test_set_is_scored_once(self):
        with (
            tempfile.TemporaryDirectory() as home,
            patch.dict(os.environ, HOME=home),
        ):
            final = self.register()
            for options in ((), ("--allow-ungraded",)):
                with self.assertRaisesRegex(ValueError, "--final"):
                    self.run_score(*options)
            for reason, change in (
                ("settings", {"settings_sha256": "0"}),
                ("qrels", {"qrels_sha256": "0"}),
                ("undecidable", {"undecidable_sha256": "0"}),
                ("weights", {"weights": {"base": "base", "s1": "s1"}}),
                ("format", {"receipt": {"format": "fp32"}}),
            ):
                self.register(**change)
                with (
                    self.subTest(reason=reason),
                    self.assertRaisesRegex(ValueError, f"run: {reason}$"),
                ):
                    self.run_score(*final)
            self.assertEqual(list(Path(home).iterdir()), [])
            self.register()
            status, result, _ = self.run_score(*final)
            self.assertEqual(status, 0)
            self.assertEqual(result["set"]["split"], "test")
            (record,) = Path(home).glob("*/*.json")
            self.assertIn("time", json.loads(record.read_text()))
            with self.assertRaisesRegex(ValueError, "already scored"):
                self.run_score(*final)

    def test_a_test_set_is_recognized_by_its_split_or_its_hash(self):
        self.write_questions("test")
        with self.assertRaisesRegex(ValueError, "--final"):
            self.run_score()
        self.write_questions("dev")
        self.write(
            "settings.toml",
            f"{SETTINGS}[sets]\ntest_sha256 ="
            f' "{sha256(self.folder / "questions.json")}"\n',
        )
        with self.assertRaisesRegex(ValueError, "--final"):
            self.run_score()

    def test_an_ungraded_test_set_gives_rankings_but_no_record(self):
        with (
            tempfile.TemporaryDirectory() as home,
            patch.dict(os.environ, HOME=home),
        ):
            self.write("grades.qrels", "")
            final = self.register()
            rankings = self.folder / "rankings.jsonl"
            for options in ((), final):
                status, result, _ = self.run_score(
                    "--rankings", str(rankings), *options
                )
                self.assertEqual((status, result), (3, None))
            self.assertEqual(len(list(jsonl(rankings))), 2)
            self.assertEqual(list(Path(home).iterdir()), [])

    def test_the_final_mode_is_only_for_the_test_set(self):
        with self.assertRaisesRegex(ValueError, "--final"):
            self.run_score("--final", str(self.folder / "final.toml"))

    def test_refuses_an_output_in_a_checkout(self):
        (self.folder / ".git").write_text("gitdir: elsewhere")
        inner = self.folder / "inner"
        inner.mkdir(mode=0o700)
        with self.assertRaisesRegex(ValueError, "Git checkout"):
            private_directory(inner)
        with self.assertRaisesRegex(ValueError, "Git checkout"):
            self.run_score()

    def test_refuses_a_dataset_without_text(self):
        self.corpus["datasets"][0]["chunks"] = []
        self.write("corpus.json", self.corpus)
        with self.assertRaisesRegex(ValueError, "dataset a has no text"):
            self.run_score()

    def test_refuses_two_arms_with_one_checkpoint(self):
        axes = np.eye(3, dtype=np.float32)
        self.arm("s2", "new", axes, axes[[0, 0]], weights_sha256="s1")
        with self.assertRaisesRegex(ValueError, "repeats the checkpoint"):
            self.run_score()

    def test_refuses_unequal_weights_of_the_fusion(self):
        self.write("settings.toml", f"{SETTINGS}weights = [1.0, 2.0]\n")
        with self.assertRaisesRegex(TypeError, "weights"):
            self.run_score()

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
