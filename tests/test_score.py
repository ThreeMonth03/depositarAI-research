"""Check the metrics, both rankers and the scoring program."""

import contextlib
import io
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from embedding import holm as program
from embedding import inputs, score
from embedding.artifacts import jsonl, private_directory, sha256
from embedding.bm25 import BM25, records, tokens
from embedding.holm import correct
from embedding.inputs import (
    digest,
    document_texts,
    load_questions,
    query_texts,
    question_hash,
)
from embedding.metrics import (
    family_bootstrap,
    fuse,
    holm,
    means,
    question_metrics,
    rank,
    tied,
)

SETTINGS = """
[bm25]
k1 = 1.2
b = 0.75
fields = { title = 3.0, notes = 1.0, tags = 2.0, resources = 1.5 }
[fusion]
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

    def test_equal_sums_give_equal_means(self):
        """Two systems find the same ranks, but for other questions."""
        grades = dict.fromkeys("abcd", 1)

        def mean(*questions):
            rows = []
            for ranks in questions:
                found = dict(zip(ranks, grades, strict=False))
                ranking = [found.get(rank, "x") for rank in range(1, 11)]
                rows.append(question_metrics(ranking, grades, set()))
            return means(rows)["ndcg_at_10"]["mean"]

        self.assertTrue(tied(mean((1,), (2, 3)), mean((1, 3), (2,))))
        self.assertTrue(tied(mean((1,), (2, 4)), mean((1, 2), (4,))))

    def test_question_order_does_not_change_the_mean(self):
        rows = [{"score": x} for x in [1.0, 1e-16, 1e-16]]
        self.assertEqual(means(rows), means(list(reversed(rows))))
        self.assertEqual(means(rows)["score"]["mean"], 1.0000000000000002 / 3)

    def test_ties_and_small_leads_in_ndcg(self):
        def mean(ideals, results):
            rows = []
            for ideal, result in zip(ideals, results, strict=True):
                grades = dict(enumerate(map(int, ideal)))
                pool = list(grades) + [None] * 10
                ranking = []
                for grade in map(int, result):
                    key = next(k for k in pool if grades.get(k, 0) == grade)
                    ranking.append(key)
                    pool.remove(key)
                rows.append(question_metrics(ranking, grades, set()))
            return means(rows)["ndcg_at_10"]["mean"]

        ideals = ["2222211111"] * 2
        a = mean(ideals, ["0200222102", "1012000122"])
        b = mean(ideals, ["0012222102", "1200000122"])
        self.assertTrue(tied(a, b))

        ideals = ["222211111", "22111111", "22221111"]
        a = mean(ideals, ["0002002210", "1000101021", "2220010111"])
        b = mean(ideals, ["1010121210", "0210001121", "0022002201"])
        self.assertGreater(b, a)
        self.assertFalse(tied(a, b))
        # Add 193 questions on which both systems score the same.
        gain = (b - a) * 3 / 196
        self.assertFalse(tied(gain))
        differences = dict.fromkeys(range(196), 0.0)
        differences[0] = (b - a) * 3
        result = family_bootstrap(differences, dict.fromkeys(differences, 0))
        self.assertEqual(result["interval_95"], [gain, gain])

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
        # b: 1/62 + 1/61, a: 1/61 + 1/63, d: 1/62, c: 1/63.
        fused = fuse((["a", "b", "c"], ["b", "d", "a"]), 60)
        self.assertEqual(fused, ["b", "a", "d", "c"])
        self.assertEqual(fuse((["b", "a"], ["a", "b"]), 60), ["a", "b"])

    def test_the_fusion_reads_fifty_results(self):
        first = [f"a{i:02}" for i in range(49)]
        # With rank 50 in the first ranking, z comes first. Rank 51 is no help.
        for more, expected in (([], "z"), (["b"], "a00")):
            fused = fuse(([*first, *more, "z"], ["z"]), 60)
            self.assertEqual(fused[0], expected)

    def test_the_constant_of_the_fusion_matters(self):
        rankings = ["a", "c", "d", "e", "b"], ["v", "w", "x", "y", "b"]
        # 1/3 is more than 1/7 + 1/7, but 1/61 is less than 1/65 + 1/65.
        self.assertEqual(fuse(rankings, 2)[0], "a")
        self.assertEqual(fuse(rankings, 60)[0], "b")

    def test_equal_sums_of_the_fusion_are_ties(self):
        first, second = ([f"{x}{i:02}" for i in range(40)] for x in "xy")
        # 1/72 + 1/88 = 1/66 + 1/99, but not with floating-point numbers.
        first[11], second[27] = "a", "a"
        first[5], second[38] = "b", "b"
        fused = fuse((first, second), 60)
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

    def test_rounding_does_not_break_a_tie(self):
        """Three seeds find the one relevant dataset at these ranks."""
        ranks = {"new": [(1, 1, 2), (1, 1, 7)], "old": [(1, 2, 7), (1, 1, 1)]}
        new, old = (
            [sum(1 / math.log2(rank + 1) for rank in q) / 3 for q in ranks[a]]
            for a in ("new", "old")
        )
        gains = {"1": new[0] - old[0], "2": new[1] - old[1]}
        self.assertNotEqual(sum(gains.values()), 0)
        result = family_bootstrap(gains, dict.fromkeys(gains, "f"))
        self.assertEqual(result["interval_95"], [0, 0])
        self.assertEqual((result["delta"], result["p"]), (0, 1))

    def test_a_small_gain_survives_in_both_ends_and_the_tails(self):
        gain = 4e-13
        result = family_bootstrap({"q": gain}, {"q": "f"})
        self.assertEqual(result["delta"], gain)
        self.assertEqual(result["interval_95"], [gain, gain])
        self.assertEqual(result["p"], 2 / 10_001)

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

    def test_a_group_spans_several_files(self):
        arms = [
            {"recipe": name, "seed": seed, "weights_sha256": f"{name}{seed}"}
            for name, seed in (("base", 0), ("new", 1), ("new", 2))
        ]
        final = {
            "settings_sha256": "same",
            "search": {},
            "test": {"sha256": {"questions": "test"}, "arm": arms},
            "dev": {"sha256": {"questions": "dev"}},
            "results": {"test.json": "test", "dev.json": "dev"},
            "groups": {
                "primary": {"test.json": [["base", "new"]]},
                "baselines": {
                    "test.json": [["base", "bm25"]],
                    "dev.json": [["base", "new"]],
                },
            },
        }
        values = {"n": 9, "families": 3, "delta": 0.1, "interval_95": [0, 1]}

        def used(split, **changes):
            files = {"settings": "same", "questions": split, **changes}
            return {"split": split, "sha256": files}

        def write(name, *tests, **changes):
            result = {
                "descriptive": False,
                "final_sha256": sha256(program.FINAL),
                "scorer_sha256": score.scorer_sha256(),
                "set": used(name.removesuffix(".json")),
                "arms": dict(enumerate(arms)),
                "comparisons": [
                    {"a": "base", "b": b, "p": p, **values} for b, p in tests
                ],
            }
            (folder / name).write_text(json.dumps({**result, **changes}))
            line = {"state": "scored", "result_sha256": sha256(folder / name)}
            with journal.open("a") as stream:
                print(json.dumps(line), file=stream)

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.enterContext(patch.dict("os.environ", HOME=temporary))
            journal = folder / program.JOURNALS / "set.jsonl"
            journal.parent.mkdir()
            change = patch.object(program, "FINAL", folder / "final.toml")
            change.start()
            self.addCleanup(change.stop)
            program.FINAL.write_text("")
            write("test.json", ("new", 0.001), ("bm25", 0.03))
            with self.assertRaisesRegex(FileNotFoundError, "dev.json"):
                list(correct(final, folder))
            write("dev.json", ("new", 0.04))
            self.assertEqual(
                [
                    (line["group"], line["result"], line["b"], line["p_holm"])
                    for line in correct(final, folder)
                ],
                [
                    ("primary", "test.json", "new", 0.001),
                    ("baselines", "test.json", "bm25", 0.06),
                    ("baselines", "dev.json", "new", 0.06),
                ],
            )
            # Nobody can improve a value after the score.
            made = (folder / "dev.json").read_text()
            (folder / "dev.json").write_text(made.replace("0.04", "0.01"))
            with self.assertRaisesRegex(ValueError, "don't have this dev"):
                list(correct(final, folder))
            new = ("new", 0.04)
            for reason, tests, changes in (
                ("listed", [], {}),
                ("listed", [new, ("other", 0.5)], {}),
                ("listed", [new, new], {}),
                ("for the set dev", [new], {"descriptive": True}),
                ("for the set dev", [new], {"set": {"split": "test"}}),
                ("another final.toml", [new], {"final_sha256": "0"}),
                ("another scorer", [new], {"scorer_sha256": "0"}),
                ("input files", [new], {"set": used("dev", questions="0")}),
                ("models and seeds", [new], {"arms": {0: arms[0]}}),
                ("models", [new], {"arms": dict(enumerate(arms[:2] * 2))}),
            ):
                write("dev.json", *tests, **changes)
                with (
                    self.subTest(tests=tests, changes=changes),
                    self.assertRaisesRegex(ValueError, f"dev.json.*{reason}"),
                ):
                    list(correct(final, folder))
            # The scores of the search are older than final.toml.
            write("dev.json", new, final_sha256=None)
            final["search"]["dev.json"] = sha256(folder / "dev.json")
            self.assertEqual(len(list(correct(final, folder))), 3)
            write("dev.json", new)
            with self.assertRaisesRegex(ValueError, "another final.toml"):
                list(correct(final, folder))
            final["search"] = {}
            # A value that isn't defined still counts as a test.
            write("dev.json", ("new", None))
            *_, last = correct(final, folder)
            self.assertEqual((last["p"], last["p_holm"]), (None, 1))
            final["results"]["again.json"] = "dev"
            write("again.json", set=used("dev", qrels="0"), arms={})
            with self.assertRaisesRegex(ValueError, "other grades"):
                list(correct(final, folder))
            del final["results"]["again.json"]
            write("dev.json", new, new)
            final["groups"]["again"] = {"dev.json": [["base", "new"]]}
            with self.assertRaisesRegex(ValueError, "listed"):
                list(correct(final, folder))


class ProgramTests(unittest.TestCase):
    """Score three datasets, two questions and two seeds of one recipe."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.output = self.folder / "out.json"
        self.rankings = self.folder / "rankings.jsonl"
        change = patch.object(score, "SETTINGS", self.folder / "round2.toml")
        change.start()
        self.addCleanup(change.stop)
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
        self.register("dev")
        self.write(
            "grades.qrels",
            "q1/1 0 a 2\nq1/1 0 b 0\nq1/1 0 c 0\nq2/1 0 a 0\nq2/1 0 b 2\n",
        )
        axes = np.eye(3, dtype=np.float32)
        self.arm("base", "base", axes, axes[[1, 0]])
        self.arm("s1", "new", axes, axes[[0, 1]], seed=1)
        self.arm("s2", "new", axes, axes[[0, 0]], seed=2)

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

    def register(self, split, settings=SETTINGS):
        questions = load_questions(self.folder / "questions.json")
        line = f'"{question_hash(questions)}" = "{split}"'
        self.write("round2.toml", f"{settings}[splits]\n{line}\n")

    def write(self, name, value):
        path = self.folder / name
        text = value if isinstance(value, str) else json.dumps(value)
        path.write_text(text, encoding="utf-8")
        path.chmod(0o600)

    def arm(
        self, name, recipe, documents, queries, seed=0, prompt=None, **receipt
    ):
        questions = [{"text": "rain"}, {"text": "風"}]
        texts = {
            "documents": document_texts(self.corpus)[0],
            "queries": query_texts(questions, prompt),
        }
        for kind, vectors in (("documents", documents), ("queries", queries)):
            path = self.folder / f"{name}-{kind}.npy"
            np.save(path, vectors)
            record = {
                "inputs_sha256": digest(texts[kind]),
                "vectors_sha256": sha256(path),
                "weights_sha256": name,
                "vocabulary_sha256": "t",
                "format": "fp32",
                "batch": 32,
                **receipt,
            }
            self.write(f"{name}-{kind}.receipt.jsonl", record)
        lines = [f'recipe = "{recipe}"', f"seed = {seed}"]
        if prompt:
            lines.append(f"query_prompt = {json.dumps(prompt)}")
        self.arms = {**getattr(self, "arms", {}), name: lines}

    def run_score(self, *options, comparisons=(("base", "new"),)):
        lines = [
            "[set]",
            'name = "fixture"',
            'questions = "questions.json"',
            'qrels = "grades.qrels"',
            'undecidable = "undecidable.json"',
            'corpus = "corpus.json"',
            'metadata = "metadata.json"',
            f"comparisons = {json.dumps(comparisons)}",
        ]
        for name, fit in self.arms.items():
            lines += [
                "[[arm]]",
                f'name = "{name}"',
                *fit,
                f'documents = "{name}-documents.npy"',
                f'queries = "{name}-queries.npy"',
            ]
        self.write("arms.toml", "\n".join(lines))
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            status = score.main(
                [str(self.folder / "arms.toml"), str(self.output), *options]
            )
        made = self.output.exists() and json.loads(self.output.read_text())
        return status, made or None, errors.getvalue()

    def assert_refused(self, reason, *options, **changes):
        """Expect an error before the program has written anything."""
        before = sorted(self.folder.rglob("*"))
        with self.assertRaisesRegex(ValueError, reason):
            self.run_score(
                "--rankings", str(self.rankings), *options, **changes
            )
        written = set(self.folder.rglob("*")).difference(before)
        self.assertLessEqual(written, {self.folder / "arms.toml"})

    def test_scores_seeds_and_comparisons(self):
        status, result, _ = self.run_score()
        self.assertEqual(result["scorer_sha256"], score.scorer_sha256())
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
        status, result, errors = self.run_score(
            "--rankings", str(self.rankings)
        )
        self.assertEqual((status, result), (3, None))
        missing = json.loads(errors)["ungraded_top10"]
        systems = ("base", "s1", "s2")
        self.assertEqual(
            missing,
            dict.fromkeys(
                ["bm25", *systems, *(f"{name}+bm25" for name in systems)], 3
            ),
        )
        first, _ = jsonl(self.rankings)
        self.assertEqual(first["ranks"]["s1"], ["a", "b", "c"])
        self.assertEqual(first["ranks"]["bm25"], ["a", "b", "c"])
        self.assertEqual(first["ranks"]["base+bm25"], ["a", "b", "c"])
        status, result, _ = self.run_score("--allow-ungraded")
        self.assertEqual(status, 0)
        self.assertTrue(result["descriptive"])
        self.assertEqual(result["arms"]["s1"]["ungraded_top10"], 3)
        self.assertIsNone(result["rankings_sha256"])
        _, result, _ = self.run_score(
            "--allow-ungraded", "--rankings", str(self.rankings)
        )
        self.assertEqual(result["rankings_sha256"], sha256(self.rankings))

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
        self.run_score("--rankings", str(self.rankings))
        first, _ = jsonl(self.rankings)
        self.assertEqual(first["ranks"]["s1"], ["b", "c", "a"])
        self.assertEqual(first["ranks"]["s1+bm25"], ["a", "b", "c"])

    def test_compares_with_keyword_search(self):
        _, result, _ = self.run_score(
            comparisons=(("base", "new"), ("base", "bm25"))
        )
        new, bm25 = result["comparisons"]
        self.assertEqual((new["b"], bm25["b"]), ("new", "bm25"))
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

    def rank_in_order(self, count):
        """Make a catalog that the only arm ranks by the dataset ID.

        Keyword search finds d12 for q1.
        """
        ids = [f"d{i:02}" for i in range(count)]
        self.corpus = {
            "datasets": [
                {"id": key, "title": "", "chunks": [i]}
                for i, key in enumerate(ids)
            ],
            "unique_chunks": [
                "rain" if i == 12 else f"text {i}" for i in range(count)
            ],
        }
        self.write("corpus.json", self.corpus)
        steps = np.linspace(0, 1, count, dtype=np.float32)
        documents = np.stack([np.cos(steps), np.sin(steps)], axis=1)
        self.arms = {}
        self.arm(
            "base", "base", documents, np.eye(2, dtype=np.float32)[[0, 0]]
        )
        return ids

    def test_no_ungraded_result_moves_up_for_an_undecided_one(self):
        ids = self.rank_in_order(16)
        undecided = {"q1/1": ["d00", "d01", "d12"], "q2/1": ["d00"]}
        self.write(
            "undecidable.json",
            {"turns": {k: {"undecidable": v} for k, v in undecided.items()}},
        )
        # In q1, d11 and the relevant d13 take the two free places. Of the
        # results without a grade, d10 is passed, and d14 stays below both.
        # In q2, no graded dataset is left for the free place.
        self.write(
            "grades.qrels",
            "".join(f"q1/1 0 {key} 0\n" for key in [*ids[2:10], "d11", "d15"])
            + "q1/1 0 d13 1\n"
            + "".join(f"q2/1 0 {key} 0\n" for key in ids[1:10]),
        )
        status, result, _ = self.run_score(comparisons=())
        self.assertEqual(status, 0)
        base = result["arms"]["base"]
        self.assertEqual(base["vector"]["ndcg_at_10"]["mean"], 0)
        self.assertAlmostEqual(
            base["decided"]["ndcg_at_10"]["mean"], 1 / math.log2(11)
        )
        self.assertEqual(base["ungraded_skipped"], 1)
        # The fusion adds d12 to the undecided d00 and d01 of q1.
        self.assertEqual(base["undecidable"], {"vector": 3, "fused": 4})

    def test_rank_51_can_take_the_place_of_an_undecided_result(self):
        ids = self.rank_in_order(60)
        self.write(
            "undecidable.json", {"turns": {"q1/1": {"undecidable": ids[9:50]}}}
        )
        self.write(
            "grades.qrels",
            "".join(f"q1/1 0 {key} 0\n" for key in ids[:9])
            + "q1/1 0 d50 1\n"
            + "".join(f"q2/1 0 {key} 0\n" for key in ids),
        )
        _, result, _ = self.run_score(
            "--rankings", str(self.rankings), comparisons=()
        )
        base = result["arms"]["base"]
        self.assertAlmostEqual(
            base["decided"]["ndcg_at_10"]["mean"], 1 / math.log2(11)
        )
        self.assertEqual(list(base["decided"]), ["ndcg_at_10"])
        self.assertEqual(base["vector"]["recall_at_50"]["mean"], 0)
        first, _ = jsonl(self.rankings)
        self.assertEqual(first["ranks"]["base"], ids[:50])

    def test_repeats_the_comparison_without_undecidable_results(self):
        # In q2, "new" ranks c, b, a and "base" ranks a, b, c. Nobody could
        # decide on c. Without it, the relevant b is first only for "new".
        axes = np.eye(3, dtype=np.float32)
        self.arms = {}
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
        self.register("public")
        status, result, _ = self.run_score()
        self.assertEqual(status, 0)
        self.assertEqual(
            result["arms"]["base"]["vector"]["ndcg_at_10"]["mean"], 1
        )

    def test_standalone_validation_checks_families_languages_and_targets(self):
        self.register("validation")
        questions = load_questions(self.folder / "questions.json")
        known = inputs.full_question_hash(questions)
        case = self.questions[0]
        (target,) = case["turns"][0]["expected"]["datasets"]
        with patch.object(inputs, "VALIDATION_SHA256", known):
            self.assertFalse(self.run_score()[1]["descriptive"])
            for row, key, value in (
                (case, "family_id", "q2"),
                (case, "language", "ja"),
                (target, "dataset_id", "c"),
            ):
                with patch.dict(row, {key: value}):
                    self.write_questions("validation")
                    self.assert_refused("a family, a language or a target")

    def test_the_registry_decides_the_split(self):
        self.write_questions("validation")
        _, result, _ = self.run_score()
        self.assertEqual(result["set"]["split"], "dev")
        self.assertFalse(result["descriptive"])
        self.questions[0]["turns"][0]["query"] = "rain?"
        self.write_questions("dev")
        _, result, _ = self.run_score()
        self.assertIsNone(result["set"]["split"])
        self.assertTrue(result["descriptive"])

    def test_the_hash_covers_the_ids_and_the_texts(self):
        def written():
            self.write_questions("dev")
            files = [str(self.folder / name) for name in names]
            stdout = io.StringIO()
            with (
                patch("sys.argv", ["inputs", *files]),
                contextlib.redirect_stdout(stdout),
            ):
                inputs.main()
            return stdout.getvalue()

        names = "corpus.json", "questions.json", ""
        first = written()
        for name, texts in (
            ("documents", document_texts(self.corpus)[0]),
            ("queries", query_texts([{"text": "rain"}, {"text": "風"}])),
        ):
            path = self.folder / f"{name}.json"
            self.assertEqual(sha256(path), digest(texts))
        self.questions.reverse()
        self.assertEqual(written(), first)
        # The first line stays, whatever else changes. The second one doesn't.
        case, seen = self.questions[0], {first}
        (target,) = case["turns"][0]["expected"]["datasets"]
        for part, name, value in (
            (case, "language", "ja"),
            (case, "family_id", "another"),
            (target, "dataset_id", "c"),
        ):
            with patch.dict(part, {name: value}):
                seen.add(written())
        self.assertEqual(len(seen), 4)
        self.assertEqual(
            {text.split()[0] for text in seen}, {first.split()[0]}
        )
        self.questions[0]["case_id"] = "q3"
        second = written()
        self.questions[0]["turns"][0]["query"] = "風?"
        self.assertEqual(len({first, second, written()}), 3)

    def test_sealed_questions_must_be_registered(self):
        self.write("round2.toml", f"{SETTINGS}[splits]\n")
        self.output.unlink(missing_ok=True)
        for split in ("test", "held-out"):
            self.write_questions(split)
            self.assert_refused(f"{split} questions aren't registered")

    def test_a_comparison_names_an_arm(self):
        self.assert_refused(
            "no arm has the recipe typo", comparisons=(("base", "typo"),)
        )

    def test_another_program_opens_the_test_set(self):
        self.register("test")
        self.assert_refused("only embedding.finals")

    def test_an_arm_can_name_the_model_that_it_must_be(self):
        for field in ("weights_sha256", "vocabulary_sha256", "format"):
            lines = self.arms["s1"]
            self.arms["s1"] = [*lines, f'{field} = "other"']
            with self.subTest(field=field):
                self.assert_refused("s1 mixes two models")
            self.arms["s1"] = lines

    def test_a_grade_needs_a_dataset_of_the_catalog(self):
        self.write("grades.qrels", "q1/1 0 a 2\nq1/1 0 d 2\n")
        self.assert_refused("outside of the catalog")

    def test_refuses_an_output_in_a_checkout(self):
        (self.folder / ".git").write_text("gitdir: elsewhere")
        inner = self.folder / "inner"
        inner.mkdir(mode=0o700)
        with self.assertRaisesRegex(ValueError, "Git checkout"):
            private_directory(inner)
        with self.assertRaisesRegex(ValueError, "Git checkout"):
            self.run_score()

    def test_names_what_others_can_read(self):
        inner = self.folder / "inner"
        inner.mkdir()
        inner.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "inner must .* mode 700"):
            private_directory(inner)
        (self.folder / "questions.json").chmod(0o644)
        with self.assertRaisesRegex(ValueError, "questions.json .* mode 600"):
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

    def test_the_weights_and_the_depth_of_the_fusion_are_fixed(self):
        for name, value in (("weights", [1.0, 2.0]), ("depth", 1)):
            settings = SETTINGS.replace(
                "[fusion]", f"[fusion]\n{name} = {value}"
            )
            self.register("dev", settings)
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(TypeError, name),
            ):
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
