"""Check agreement and third-judge packets independently of the merge."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from embedding import merge_votes as votes


class VoteTests(unittest.TestCase):
    def test_agreement(self):
        # Four votes, two exact matches. Both marginals are (2, 1, 1).
        # Chance is 6/16. Quadratic disagreement is 2/16 versus 22/64.
        # All four agree on relevance.
        first = {
            "a": dict(enumerate([0, 0, 1, 2])),
            "b": dict(enumerate([0, 0, 2, 1])),
        }
        got = votes.agreement(list(range(4)), {}, first, {})
        self.assertEqual(got["kappa"], 0.2)
        self.assertEqual(got["kappa_quadratic"], 0.636)
        self.assertEqual(got["kappa_relevant_or_not"], 1)
        self.assertIsNone(votes.kappa([(0, 0)], lambda a, b: float(a == b)))
        self.assertEqual(votes.settle([2]), 2)

    def test_duplicate_and_seeded_packets(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        packet = root / "packets"
        packet.mkdir()
        pairs = [{"pair": i, "grade": 1} for i in range(32)]
        path = packet / "one.json"
        path.write_text(json.dumps([pairs[0]] * 2))
        with self.assertRaisesRegex(SystemExit, "repeated"):
            votes.answers(packet)
        path.write_text(json.dumps([{"pairs": [p]} for p in pairs]))
        votes.pack(root, set(range(32)))
        rng = random.Random(26)
        names = ("claude", "codex")
        expected = [rng.choice(names) for _ in pairs]
        for name in names:
            files = sorted((root / f"third-{name}").glob("*.json"))
            blocks = [json.loads(p.read_text()) for p in files]
            self.assertEqual(len(blocks[0]), 12)
            self.assertEqual(
                [q["pairs"][0]["pair"] for block in blocks for q in block],
                [i for i, n in enumerate(expected) if n == name],
            )
