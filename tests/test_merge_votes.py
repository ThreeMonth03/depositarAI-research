"""Merge invented votes on an invented pool."""

import contextlib
import io
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from embedding import merge_votes
from embedding.search import toml_table

# The votes of both judges, the third one, and the grade.
VOTES = {
    "a": (2, 2, None, 2),
    "b": (0, 1, 1, 1),
    "c": (0, 1, 2, 1),
    "d": (None, 2, 1, 1),
    "e": (None, None, None, None),
    "f": (0, None, None, None),
    # This pair has the grade 2 from an older pool.
    "old": (0, 2, 0, 2),
}


class MergeTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(folder)
        self.pool = self.root / "pool-1"
        self.pool.mkdir(mode=0o700)
        self.write("qrels", "q0/1 0 a 2\n")
        self.write("undecidable.json", {"turns": {}})
        names = ("qrels", "undecidable.json")
        files = dict(zip(("qrels", "undecidable"), names, strict=True))
        tables = [toml_table(f"[{name}]", files) for name in ("set", "known")]
        self.write("sets.toml", "\n".join(tables))
        # Two questions, and an old pair with a grade.
        pairs = {name: ["q1/1", name] for name in "abc"}
        pairs |= {name: ["q2/1", name] for name in "def"}
        pairs["old"] = ["q0/1", "a"]
        self.write("pool-1/map.json", pairs)
        packet = [
            {"question": key, "pairs": [{"pair": p} for p in codes]}
            for key, codes in (("q1", "abc"), ("q2", "def"), ("q0", ["old"]))
        ]
        self.write("pool-1/packets/001.json", packet)
        for place, judge in enumerate(merge_votes.JUDGES):
            votes = {name: row[place] for name, row in VOTES.items()}
            self.answer(judge, votes)

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(exist_ok=True)
        text = value if isinstance(value, str) else json.dumps(value)
        path.write_text(text, encoding="utf-8")
        path.chmod(0o600)

    def answer(self, folder, votes):
        rows = [
            {"pair": pair, "grade": grade} for pair, grade in votes.items()
        ]
        self.write(Path(self.pool.name, folder, "001.json"), rows)

    def merge(self):
        with contextlib.redirect_stdout(io.StringIO()) as text:
            args = [str(self.root / "sets.toml"), str(self.pool)]
            merge_votes.main(args)
        return json.loads(text.getvalue())

    def refuse(self, reason):
        before = self.read_all()
        with self.assertRaisesRegex(SystemExit, reason):
            self.merge()
        after = self.read_all()
        for name in ("qrels", "undecidable.json", "grades.jsonl"):
            self.assertEqual(after.get(name), before.get(name))

    def read_all(self):
        files = (path for path in self.root.rglob("*") if path.is_file())
        return {str(p.relative_to(self.root)): p.read_text() for p in files}

    def packed(self):
        """List the pairs of each third judge."""
        return {
            name: [
                pair["pair"]
                for path in (self.pool / f"third-{name}").glob("*.json")
                for question in json.loads(path.read_text())
                for pair in question["pairs"]
            ]
            for name in merge_votes.JUDGES
        }

    def answer_third(self):
        for name, pairs in self.packed().items():
            votes = {pair: VOTES[pair][2] for pair in pairs}
            self.answer(f"third-{name}-out", votes)

    def complete(self, stop=None):
        """Merge a new pool, and repeat the call that ends at this file."""
        self.setUp()
        replace, count = Path.replace, itertools.count()

        def replace_or_end(path, target):
            if next(count) == stop:
                raise KeyboardInterrupt
            return replace(path, target)

        with mock.patch.object(Path, "replace", replace_or_end):
            for prepare in (lambda: None, self.answer_third):
                prepare()
                try:
                    self.merge()
                except KeyboardInterrupt:
                    self.merge()
        return next(count)

    def test_two_calls_settle_the_differences(self):
        report = self.merge()
        self.assertEqual((report["pairs"], report["differences"]), (6, 4))
        self.assertEqual(report["undecided"], {"claude": 2, "codex": 2})
        self.assertEqual(
            (report["decided_by_both"], report["same"]), (3, 0.333)
        )
        self.assertEqual(
            report["votes_on_pairs_with_an_old_grade"],
            {"2": {"claude": {"0": 1}, "codex": {"2": 1}}},
        )
        # The third judges see each disputed pair once, and no vote. An old
        # grade doesn't change.
        self.assertEqual(
            sorted(itertools.chain(*self.packed().values())),
            ["b", "c", "d", "f", "old"],
        )
        self.refuse("third judge isn't finished")
        self.answer_third()
        again = self.merge()["votes_on_pairs_with_an_old_grade"]
        self.assertEqual(again["2"]["result"], {"0": 1})
        self.assertEqual(
            (self.root / "qrels").read_text().splitlines(),
            [
                "q0/1 0 a 2",
                "q1/1 0 a 2",
                "q1/1 0 b 1",
                "q1/1 0 c 1",
                "q2/1 0 d 1",
            ],
        )
        self.assertEqual(
            json.loads((self.root / "undecidable.json").read_text()),
            {"turns": {"q2/1": {"undecidable": ["e", "f"]}}},
        )

    def test_an_incomplete_answer_changes_nothing(self):
        before = (self.root / "qrels").read_text()
        for votes, reason in (
            ({"a": 2}, "a judge isn't finished"),
            ({"a": 3}, "001.json: a repeated or invalid vote"),
            ({"a": True}, "001.json: a repeated or invalid vote"),
        ):
            self.answer("codex", votes)
            self.refuse(reason)
        self.assertEqual((self.root / "qrels").read_text(), before)

    def test_a_retry_after_an_interruption_makes_the_same_files(self):
        files = self.complete()
        expected = self.read_all()
        self.assertIn("grades.jsonl", expected)
        self.assertGreaterEqual(files, 6)
        # The same command after a complete merge changes nothing.
        self.merge()
        self.assertEqual(self.read_all(), expected)
        for stop in range(files):
            with self.subTest(replaced=stop):
                self.complete(stop)
                self.assertEqual(self.read_all(), expected)

    def test_a_vote_counts_once_and_is_never_replaced(self):
        self.merge()
        self.answer_third()
        for name in merge_votes.JUDGES:
            self.answer(f"third-{name}-out", {"b": 1})
        self.refuse("two third votes")
        self.answer_third()
        self.merge()
        votes = {name: row[0] for name, row in VOTES.items()}
        self.answer("codex", {**votes, "a": 1})
        self.refuse("other votes of a pool of this name")

    def test_a_grade_follows_from_its_votes(self):
        self.complete()
        path = self.root / "qrels"
        path.write_text(path.read_text().replace("q1/1 0 a 2", "q1/1 0 a 1"))
        self.refuse("other grades than the set")
        path = self.root / "grades.jsonl"
        text = path.read_text()
        changed = text.replace('"grade": 2, "all"', '"grade": 1, "all"')
        self.assertNotEqual(changed, text)
        path.write_text(changed)
        self.refuse("a grade that its votes don't give")

    def test_the_known_set_can_have_a_pool_of_the_same_name(self):
        votes = {"key": "q0/1", "dataset": "a", "grade": 2, "all": [2, 2]}
        old = json.dumps({**votes, "round": self.pool.name})
        for name in ("qrels", "undecidable.json"):
            text = (self.root / name).read_text()
            self.write(f"known/{name}", text)
        self.write("known/grades.jsonl", old)
        self.write("qrels", "")
        sets = (self.root / "sets.toml").read_text()
        head, known = sets.split("[known]")
        for name in ("qrels", "undecidable.json"):
            known = known.replace(f'"{name}"', f'"known/{name}"')
        self.write("sets.toml", f"{head}[known]{known}")
        self.merge()
        self.answer_third()
        self.merge()
        self.assertNotIn("q0/1", (self.root / "qrels").read_text())

    def test_every_combination_of_three_votes(self):
        for votes in itertools.product(merge_votes.GRADES, repeat=3):
            decided = sorted(vote for vote in votes if vote is not None)
            if len(decided) == 3:
                expected = decided[1]
            elif len(decided) == 2:
                expected = decided[0]
            else:
                expected = None
            self.assertEqual(merge_votes.settle(votes), expected, votes)


if __name__ == "__main__":
    unittest.main()
