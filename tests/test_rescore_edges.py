"""Check the scope of a replay and the shape of empty metrics."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from embedding import rescore


class ReplayTests(unittest.TestCase):
    def test_empty_containers_have_a_place(self):
        self.assertEqual(
            rescore.values({"a": [], "b": {}}), {"a": [], "b": {}}
        )

    def test_copies_and_all_search_scores(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in (
            "stage-5.json",
            "projection-x.json",
            "stage-5.undecidable.gz",
        ):
            (root / name).touch()
        self.assertEqual(
            rescore.saved_grades(root, "stage-5"),
            {"undecidable": str(root / "stage-5.undecidable.gz")},
        )
        with patch.object(rescore, "score_again", return_value=3) as score:
            self.assertEqual(rescore.check(root, root), 3)
            self.assertEqual(score.call_args.args[1], "projection-x")
            (root / "projection-x.json").unlink()
            self.assertEqual(rescore.check(root, root), 3)
            self.assertEqual(score.call_args.args[1], "stage-5")
