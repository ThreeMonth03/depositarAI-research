"""Verify chunk selection at the cap and grouped training positives."""

import unittest

from embedding.chunk_data import CAP, chunk_rows
from embedding.chunk_dev import score
from embedding.train import batch_inputs


def fixture_tokenizer(prompts, **options):
    if (
        options["max_length"] != CAP
        or not options["truncation"]
        or not options["return_offsets_mapping"]
        or not options["return_special_tokens_mask"]
    ):
        raise AssertionError("selection must use the trainer's token budget")
    offsets, masks = [], []
    for prompt in prompts:
        retained = min(CAP - 2, len(prompt))
        offsets.append(
            [(0, 0), *((i, i + 1) for i in range(retained)), (0, 0)]
        )
        masks.append([1, *([0] * retained), 1])
    return {"offset_mapping": offsets, "special_tokens_mask": masks}


class ChunkDataTests(unittest.TestCase):
    def test_positive_and_negative_mine_only_retained_body_evidence(self):
        body = "x" * CAP + " riverdelta\nriver\nriver"
        source = {
            "query": "riverdelta",
            "document": {
                "id": "positive",
                "title": "riverdelta",
                "text": body,
            },
            "negatives": [{"id": "negative", "title": "", "text": body}],
        }
        (row,) = chunk_rows(
            [source],
            fixture_tokenizer,
            str.splitlines,
            lambda title, chunk: f"{title}\t{chunk}",
        )
        for doc in (row["document"], *row["negatives"]):
            self.assertEqual(doc["chunk_index"], 1)
            self.assertEqual(doc["text"], "river")
        self.assertEqual(row["document"]["prompt"], "riverdelta\triver")

    def test_alternate_chunks_are_distinct_but_not_false_negatives(self):
        first = {"id": "shared", "prompt": "first"}
        second = {"id": "shared", "prompt": "second"}
        third = {"id": "other", "prompt": "third"}
        rows = [
            {"query": "a", "document": first, "negatives": [third]},
            {"query": "b", "document": second, "negatives": []},
        ]
        _, prompts, targets, blocked = batch_inputs(rows)
        self.assertEqual(prompts, ["first", "second", "third"])
        self.assertEqual(targets, [0, 1])
        self.assertEqual(blocked, [(0, 1), (1, 0)])

    def test_anchor_at_one_is_paired_on_anchored_turns(self):
        turns = [
            {
                "key": "a",
                "anchors": ["p"],
                "grades": {"p": 2},
                "undecidable": [],
            },
            {"key": "b", "anchors": [], "grades": {"p": 1}, "undecidable": []},
        ]
        results = score(
            turns,
            {
                "A": {"a": ["n", "p"], "b": ["p"]},
                "C1": {"a": ["p"], "b": ["p"]},
            },
            {"A": 10.0, "C1": 11.0},
        )
        metric = results["paired"]["C1-A"]["anchor_at_1"]
        self.assertEqual(metric, {"n": 1, "delta": 1, "interval_95": [1, 1]})
        self.assertEqual(results["arms"]["A"]["unjudged_top10"], 1)


if __name__ == "__main__":
    unittest.main()
