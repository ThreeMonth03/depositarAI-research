"""Check the pool for the judges and the two groups of questions."""

import contextlib
import io
import json
import math
import random
import tempfile
import tomllib
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from embedding import pool, score, title_words
from embedding.inputs import load_questions, question_hash

SETTINGS = """
[bm25]
k1 = 1.2
b = 0.75
fields = { title = 3.0, notes = 1.0, tags = 2.0, resources = 1.5 }
[fusion]
constant = 60
[splits]
"""
NAMES = [f"set-{number:02}" for number in range(40)]
TURN = 1


def key_of(name):
    """Give the key of a question, as the scorer makes it."""
    return f"{name}/{TURN}"


def case(key, text, target, language="en"):
    datasets = [{"dataset_id": target, "role": "anchor"}]
    expected = {"behavior": "search", "datasets": datasets}
    return {
        "case_id": key,
        "family_id": key,
        "language": language,
        "turns": [{"turn": TURN, "query": text, "expected": expected}],
    }


class KeeperTests(unittest.TestCase):
    """Give each test a catalog of 40 datasets and files for its sets."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        change = patch.object(score, "SETTINGS", self.folder / "round2.toml")
        change.start()
        self.addCleanup(change.stop)
        self.write("round2.toml", SETTINGS)
        self.titles = {name: f"Title of {name}" for name in NAMES}
        self.config = ""

    def write(self, name, value):
        text = value if isinstance(value, str) else json.dumps(value)
        path = self.folder / name
        path.write_text(text, encoding="utf-8")
        path.chmod(0o600)
        return str(path)

    def add_set(self, table, cases, grades, undecided=()):
        """Write a set and add its table to the file for the programs."""
        chunks = [f"text of {name}" for name in NAMES]
        datasets = [
            {"id": name, "title": self.titles[name], "chunks": [place]}
            for place, name in enumerate(NAMES)
        ]
        corpus = {"datasets": datasets, "unique_chunks": chunks}
        lines = [f"{key} 0 {name} {g}\n" for (key, name), g in grades.items()]
        turns = {}
        for key, name in undecided:
            turns.setdefault(key, {"undecidable": []})["undecidable"] += [name]
        files = {
            "questions": {"split": "made-up", "cases": cases},
            "qrels": "".join(lines),
            "undecidable": {"turns": turns},
            "corpus": corpus,
            "metadata": [],
        }
        self.config += f'[{table}]\nname = "{table}"\n'
        for name, value in files.items():
            self.write(f"{table}-{name}.json", value)
            self.config += f'{name} = "{table}-{name}.json"\n'
        return self.write("sets.toml", self.config)

    def write_rankings(self, name, rows):
        lines = [json.dumps({"key": k, "ranks": r}) for k, r in rows.items()]
        return self.write(name, "\n".join(lines) + "\n")

    def run_program(self, program, *arguments):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            program.main(list(map(str, arguments)))
        return json.loads(output.getvalue())


class PoolTests(KeeperTests):
    def setUp(self):
        super().setUp()
        self.output = self.folder / "round"
        self.output.mkdir(mode=0o700)

    def known_set(self, questions=30, **changes):
        """Every known question has 3 relevant and 17 other datasets."""
        cases = [
            case(f"known{number}", f"known text {number}", NAMES[0])
            for number in range(questions)
        ]
        grades = {
            (key_of(f"known{number}"), name): (
                1 + place % 2 if place < 3 else 0
            )
            for number in range(questions)
            for place, name in enumerate(NAMES[:20])
        }
        return self.add_set("known", cases, grades, **changes)

    def packets(self):
        files = sorted((self.output / "packets").iterdir())
        return [json.loads(path.read_text()) for path in files]

    def test_the_pool_has_each_open_pair_once(self):
        cases = [
            case("q1", "first text", NAMES[39]),
            case("q2", "second text", NAMES[0]),
        ]
        grades = {("q1/1", NAMES[1]): 0, ("q2/1", NAMES[0]): 2}
        self.add_set("set", cases, grades, undecided=[("q1/1", NAMES[2])])
        sets = self.known_set(1)
        other = [*NAMES[5:15], NAMES[30]]
        first = self.write_rankings(
            "first.jsonl",
            {
                "q1/1": {"a": NAMES[:12], "b": other},
                "q2/1": {"a": NAMES[:12], "b": NAMES[:12]},
            },
        )
        second = self.write_rankings(
            "second.jsonl",
            {"q1/1": {"c": NAMES[20:22]}, "q2/1": {"c": NAMES[:2]}},
        )
        counts = self.run_program(pool, sets, self.output, first, second)
        # Without the graded, the undecided and those below rank ten, but with
        # the target of q1, which no system has found.
        places = [0, *range(3, 15), 20, 21, 39]
        expected = [("q1/1", NAMES[place]) for place in places]
        expected += [("q2/1", name) for name in NAMES[1:10]]
        codes = json.loads((self.output / "map.json").read_text())
        pairs = [tuple(pair) for pair in codes.values()]
        new = [pair for pair in pairs if not pair[0].startswith("known")]
        self.assertEqual(sorted(new), expected)
        self.assertEqual(counts["known"], round(0.1 * len(expected)))
        self.assertEqual(len(set(pairs)), counts["pairs"])
        for name in ("map.json", "packets/001.json"):
            mode = (self.output / name).stat().st_mode
            self.assertEqual(mode & 0o777, 0o600)

    def many(self):
        """Run a pool with 600 open pairs."""
        cases = [case(f"q{n}", f"text {n}", NAMES[0]) for n in range(60)]
        self.add_set("set", cases, {})
        sets = self.known_set()
        rows = {key_of(f"q{n}"): {"system-x": NAMES[:10]} for n in range(60)}
        rankings = self.write_rankings("r.jsonl", rows)
        counts = self.run_program(pool, sets, self.output, rankings)
        return counts, json.loads((self.output / "map.json").read_text())

    def test_one_pair_in_ten_has_a_grade(self):
        counts, codes = self.many()
        self.assertEqual((counts["pairs"], counts["known"]), (660, 60))
        known = [pair for pair in codes.values() if pair[0].startswith("k")]
        relevant = sum(name in NAMES[:3] for _, name in known)
        # Five questions have only 15 relevant datasets, fewer than half.
        self.assertEqual((len(known), relevant), (60, 15))
        self.assertEqual(len({key for key, _ in known}), 5)

    def test_at_most_half_of_the_known_pairs_are_relevant(self):
        self.add_set("set", [case("q", "text", NAMES[0])], {})
        sets = self.known_set(2)
        lines = [
            f"{key_of(f'known{number}')} 0 {name} {int(place < 9)}\n"
            for number in range(2)
            for place, name in enumerate(NAMES)
        ]
        self.write("known-qrels.json", "".join(lines))
        config = tomllib.loads(Path(sets).read_text())["known"]
        known = score.QuestionSet(config, self.folder)
        pairs = pool.draw_known(known, 16, random.Random(1))
        grades = Counter(known.grades[key][name] for key, name in pairs)
        self.assertEqual(grades, {0: 8, 1: 8})
        # They come from both questions, not from the first one alone.
        relevant = {key for key, name in pairs if name in NAMES[:9]}
        self.assertEqual(len(relevant), 2)

    def test_a_packet_tells_nothing_about_the_systems(self):
        _, codes = self.many()
        packets = self.packets()
        shown = []
        for packet in packets:
            self.assertLessEqual(sum(len(q["pairs"]) for q in packet), 60)
            for question in packet:
                self.assertEqual(question.keys(), {"question", "pairs"})
                for pair in question["pairs"]:
                    self.assertEqual(pair.keys(), {"pair", "dataset"})
                    self.assertEqual(
                        pair["dataset"].keys(), {"title", "description"}
                    )
                    key, name = codes[pair["pair"]]
                    number = key.split("/")[0].lstrip("knowq")
                    self.assertTrue(question["question"].endswith(number))
                    self.assertIn(name, pair["dataset"]["title"])
                    shown.append(pair["pair"])
        self.assertEqual(sorted(shown), sorted(codes))
        text = json.dumps(packets)
        for hidden in ("system-x", key_of(""), "known0", '"q0'):
            self.assertNotIn(hidden, text)
        # Neither the questions nor their datasets stay in the given order.
        asked = [q["question"] for packet in packets for q in packet]
        given = sorted(asked, key=lambda text: int(text.split()[-1]))
        self.assertNotEqual(asked, given)
        orders = {
            tuple(codes[pair["pair"]][1] for pair in question["pairs"])
            for packet in packets
            for question in packet
        }
        self.assertGreater(len(orders), 30)

    def test_wrong_input_is_refused(self):
        grades = {("q/1", name): 0 for name in NAMES[:10]}
        cases = [case("q", "text", NAMES[0])]
        self.add_set("set", cases, grades)
        sets = self.known_set(1)

        def refuse(reason, rows):
            rankings = self.write_rankings("r.jsonl", rows)
            with self.assertRaisesRegex(ValueError, reason):
                pool.main([sets, str(self.output), rankings])
            self.assertEqual(list(self.output.iterdir()), [])

        refuse("has a grade", {"q/1": {"a": NAMES[:20]}})
        new = {"a": NAMES[10:20]}
        refuse("other questions", {"q/1": new, "p/1": new})
        cases = [case("q", "text", NAMES[0]), case("known0", "x", NAMES[0])]
        self.config = ""
        self.add_set("set", cases, {})
        self.known_set(1)
        refuse("same key", {"q/1": new, "known0/1": new})
        refuse("all systems", {"q/1": new, "known0/1": {"b": NAMES[:9]}})
        (self.output / "old").touch()
        with self.assertRaisesRegex(ValueError, "empty"):
            pool.main([sets, str(self.output), "r.jsonl"])


class CardTests(unittest.TestCase):
    def test_a_long_record_is_cut_and_says_so(self):
        record = {"title": "Name", "notes": None, "tags": [], "resources": []}
        self.assertEqual(pool.card(record), {"title": "Name"})
        files = [{"name": "n" * 130, "format": None}] * 42
        card = pool.card(
            {
                **record,
                "notes": "x" * 1501,
                "tags": ["t"] * 31,
                "resources": files,
                "start_time": None,
                "end_time": "2020",
            }
        )
        self.assertEqual(card["description"], "x" * 1500 + " [cut]")
        self.assertEqual(len(card["tags"]), 30)
        self.assertEqual(card["files"], ["n" * 120 + " (?)"] * 40)
        self.assertEqual(card["files_not_shown"], 2)
        self.assertEqual(card["period"], [None, "2020"])

    def test_a_place_becomes_its_bounds(self):
        ring = [[[1.5, -2], [3, 4], [1.5, 7.25]]]
        shape = json.dumps({"type": "Polygon", "coordinates": ring})
        self.assertEqual(
            pool.place(shape), "lon 1.500..3.000 lat -2.000..7.250"
        )
        for text in ("somewhere", '{"coordinates": []}', '{"type": "Point"}'):
            self.assertEqual(pool.place(text), text)
        self.assertIsNone(pool.place(None))


class TitleWordTests(KeeperTests):
    def test_words(self):
        self.assertEqual(
            title_words.words("甲乙丙丁 Green data ＲＥＤ of ab12 戊"),
            {"甲乙", "乙丙", "丙丁", "green", "red"},
        )

    def test_a_common_word_does_not_count(self):
        titles = ["Green circle"] * 3 + ["Red circle"] * 4 + ["Other"] * 93
        catalog = [
            {"id": str(number), "title": title}
            for number, title in enumerate(titles)
        ]
        questions = [
            {"text": text, "targets": targets}
            for text, targets in (
                ("which is green", {"0"}),
                ("which is green", {"3"}),
                ("which is green", {"0", "3"}),
                ("a red circle", {"3"}),
            )
        ]
        # "green" is in 3 of 100 titles, "red" in 4 and "circle" in 7.
        self.assertEqual(
            title_words.share_a_word(questions, catalog),
            [True, False, True, False],
        )

    def results(self):
        """Score four questions with BM25, and return the files."""
        self.titles[NAMES[5]] = "甲乙丙丁"
        self.titles[NAMES[6]] = "Green circle"
        cases = [
            case("q1", "戊乙丙己", NAMES[5], "zh"),
            case("q2", "戊己庚", NAMES[5], "zh"),
            case("q3", "戊己 circle", NAMES[6], "mixed"),
            case("q4", "circle", NAMES[6], "en"),
        ]
        targets = {"q1": 5, "q2": 5, "q3": 6, "q4": 6}
        self.grades = {
            (key_of(key), name): 2 * (place == target)
            for key, target in targets.items()
            for place, name in enumerate(NAMES)
        }
        sets = self.add_set("set", cases, self.grades)
        questions = load_questions(self.folder / "set-questions.json")
        line = f'{question_hash(questions)} = "validation"\n'
        self.write("round2.toml", SETTINGS + line)
        config = tomllib.loads(Path(sets).read_text())["set"]
        files = (self.folder / "r.jsonl", self.folder / "result.json")
        rankings, result = files
        loaded = score.QuestionSet(config, self.folder)
        score.score_set(loaded, [], [], result, rankings)
        return sets, rankings, result

    def test_each_group_has_its_own_mean(self):
        groups = self.run_program(title_words, *self.results())
        # q1 and q3 find their dataset first. Nothing matches q2, so its
        # dataset has rank 6 by its ID. The English question is in no group.
        self.assertEqual(
            groups["title_word"],
            {"questions": 2, "ndcg_at_10": {"bm25": {"n": 2, "mean": 1}}},
        )
        other = groups["no_title_word"]
        self.assertEqual(other["questions"], 1)
        self.assertAlmostEqual(
            other["ndcg_at_10"]["bm25"]["mean"], 1 / math.log2(7)
        )

    def test_the_result_must_come_from_the_same_files(self):
        sets, rankings, result = self.results()
        made = json.loads(result.read_text())

        def refuse(reason):
            with self.assertRaisesRegex(ValueError, reason):
                self.run_program(title_words, sets, rankings, result)

        self.write("result.json", {**made, "descriptive": True})
        refuse("descriptive")
        self.write("result.json", made)
        rows = [json.loads(line) for line in rankings.read_text().splitlines()]
        rows[0]["ranks"]["bm25"].reverse()
        self.write_rankings(
            "r.jsonl", {row["key"]: row["ranks"] for row in rows}
        )
        refuse("the means of the result")
        path = self.folder / "set-qrels.json"
        path.write_text(
            path.read_text().replace("q4/1 0 set-06 2", "q4/1 0 set-06 1")
        )
        refuse("other files")

    def test_a_model_has_a_mean_alone_and_fused(self):
        values = {"ndcg_at_10": {"n": 1, "mean": 0.5}}
        fused = {"ndcg_at_10": {"n": 1, "mean": 0.7}}
        result = {
            "bm25": {"vector": values},
            "arms": {"new": {"vector": values, "fused": fused}},
        }
        found = title_words.result_means(result)
        self.assertEqual(
            {name: values["mean"] for name, values in found.items()},
            {"bm25": 0.5, "new": 0.5, "new+bm25": 0.7},
        )


if __name__ == "__main__":
    unittest.main()
