"""Keep planned comparisons and identities together across files."""

import unittest
from pathlib import Path
from unittest.mock import patch

from embedding import holm


class HolmTests(unittest.TestCase):
    def test_omitted_file_and_group_size(self):
        pairs = [["a", "b"], ["a", "c"]]
        plan = {
            "groups": {"one": {"dev": pairs}},
            "results": {"dev": "dev", "test": "test"},
        }
        result = {
            "set": {"split": "dev", "sha256": {}},
            "comparisons": [
                {
                    "a": a,
                    "b": b,
                    "n": 1,
                    "families": 1,
                    "delta": 0,
                    "interval_95": [0, 0],
                    "p": p,
                }
                for (a, b), p in zip(pairs, [0.01, None], strict=True)
            ],
        }
        with patch.object(holm, "load_result", return_value=result) as load:
            self.assertEqual(
                list(holm.load_results(plan, Path(), without=("test",))),
                ["dev"],
            )
            load.assert_called_once()
            plan["results"].pop("test")
            first, second = holm.correct(plan, Path())
            self.assertEqual(
                (first["tests"], first["p_holm"], second["p_holm"]),
                (2, 0.02, 1),
            )

    def test_seed_order_is_part_of_the_plan(self):
        arms = [{"recipe": "r", "seed": i} for i in (1, 2)]
        plan = {
            "results": {"dev": "dev"},
            "settings_sha256": "s",
            "dev": {"sha256": {}, "arm": arms},
            "groups": {},
        }
        result = {
            "scorer_sha256": holm.scorer_sha256(),
            "set": {"sha256": {"settings": "s"}},
            "arms": dict(enumerate(reversed(arms))),
        }
        with self.assertRaisesRegex(ValueError, "models and seeds"):
            holm.check_origin(plan, "dev", result)
