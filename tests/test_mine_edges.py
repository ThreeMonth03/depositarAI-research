"""Check mining with two distinct rankings and fixed vectors."""

import unittest
from unittest.mock import Mock

import numpy as np

from embedding import mine
from embedding.prompts import document_prompt, query_prompt


def row(k, query, text):
    doc = {"title": k, "text": text, "id": k, "family": k}
    return {"document": doc, "known": [k], "source": "s", "query": query}


class MiningTests(unittest.TestCase):
    def test_reject_known_and_unrelated_portals(self):
        a = row("a", "rain", "flood")
        b = row("b", "tree", "rock")
        b["document"]["id"] = "#"
        a["known"] = ["a", "#"]
        self.assertFalse(mine.eligible(a, b))
        a["known"] = ["a"]
        a["document"]["facets"] = {"year": "2000"}
        b["document"]["facets"] = {"year": "2001"}
        self.assertFalse(mine.eligible(a, b))
        self.assertFalse(
            mine.portal_conflict(
                {**a["document"], "title": "weather"},
                {**b["document"], "title": "soil"},
            )
        )

    def test_alias_at_cut(self):
        item = row("a", "rain", "x" * 1399 + "y" + "z")
        self.assertIn("x" * 1399 + "y", mine.aliases(item))

    def test_order_and_duplicate(self):
        rows = [
            row("a", "rain", "sky"),
            row("b", "wind", "rainfall"),
            row("c", "snow", "ice"),
        ]
        model = Mock()
        model.encode.side_effect = [
            np.eye(3),
            np.array([[0, 1, 2], [1, 0, 0], [0, 1, 0]]),
        ]
        first, _, _ = mine.mine_group(rows, model)
        self.assertEqual([d["id"] for d in first["negatives"]], ["b", "c"])
        self.assertEqual(
            model.encode.call_args_list[0].args,
            ([document_prompt(r["document"]) for r in rows], 128),
        )
        self.assertEqual(
            model.encode.call_args_list[1].args,
            ([query_prompt(r["query"]) for r in rows], 64),
        )
        model.encode.side_effect = [
            np.eye(3),
            np.array([[0, 2, 1], [1, 0, 0], [0, 1, 0]]),
        ]
        first, _, _ = mine.mine_group(rows, model)
        self.assertEqual([d["id"] for d in first["negatives"]], ["b", "c"])
        model.encode.side_effect = [
            np.array([[1, 0], [0.82, 0], [0, 1]]),
            np.ones((3, 2)),
        ]
        first, _, _ = mine.mine_group(rows, model)
        self.assertEqual([d["id"] for d in first["negatives"]], ["c"])
        rows.append(row("d", "ocean", "tide"))
        model.encode.side_effect = [np.eye(4), np.array([[0, 1, 3, 2]] * 4)]
        first, *_ = mine.mine_group(rows, model)
        self.assertEqual([d["id"] for d in first["negatives"]], ["b", "c"])
