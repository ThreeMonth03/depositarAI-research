"""Merge invented votes on an invented pool."""

import contextlib
import io
import itertools
import json
import tempfile
import unittest
from pathlib import Path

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
        # Two questions, and an old pair that nobody finds relevant now.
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
            self.answer(judge, {**votes, "old": 0})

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
        with self.assertRaisesRegex(SystemExit, reason):
            self.merge()

    def test_two_calls_settle_the_differences(self):
        report = self.merge()
        self.assertEqual((report["pairs"], report["differences"]), (6, 4))
        self.assertEqual(report["undecided"], {"claude": 2, "codex": 2})
        self.assertEqual(
            (report["decided_by_both"], report["same"]), (3, 0.333)
        )
        self.assertEqual(
            report["votes_on_pairs_with_an_old_grade"],
            {"2": {"claude": {"0": 1}, "codex": {"0": 1}}},
        )
        # The third judges see each disputed pair once, and no vote.
        packed = {
            name: [
                pair["pair"]
                for path in (self.pool / f"third-{name}").glob("*.json")
                for question in json.loads(path.read_text())
                for pair in question["pairs"]
            ]
            for name in merge_votes.JUDGES
        }
        self.assertEqual(
            sorted(itertools.chain(*packed.values())), ["b", "c", "d", "f"]
        )
        self.refuse("third judge isn't finished")
        for name, pairs in packed.items():
            votes = {pair: VOTES[pair][2] for pair in pairs}
            self.answer(f"third-{name}-out", votes)
        self.merge()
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
