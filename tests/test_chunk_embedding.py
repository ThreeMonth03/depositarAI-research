"""Verify chunk selection at the cap and grouped training positives."""

import json
import tempfile
import tomllib
import unittest
from pathlib import Path

from embedding.artifacts import sha256, write_jsonl
from embedding.chunk_data import CAP, chunk_rows
from embedding.chunk_dev import score
from embedding.chunk_screen import apply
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


class CoordinatorScreenTests(unittest.TestCase):
    def test_filters_all_pairs_and_negatives_for_the_dropped_query(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            whole, chunks, digest = screened_fixture(root)
            output = root / "filtered"
            result = apply(root, digest, whole, chunks, output)
            self.assertEqual(result["remaining_pairs"], 2)
            self.assertEqual(result["removed_pairs"], 2)
            self.assertEqual(result["remaining_negatives"], 1)
            self.assertEqual(result["removed_negatives"], 2)
            recipes = []
            for arm, source in (("C1-refit", whole), ("C2-chunk", chunks)):
                rows = source.read_bytes().splitlines(keepends=True)
                pairs = output / f"{arm}.jsonl"
                self.assertEqual(pairs.read_bytes(), rows[0] + rows[2])
                self.assertEqual(result[arm]["pairs_sha256"], sha256(pairs))
                with (output / f"{arm}.toml").open("rb") as stream:
                    recipes.append(tomllib.load(stream)["training"])
            control, candidate = recipes
            self.assertEqual(control.pop("document_tokens"), 192)
            self.assertEqual(candidate.pop("document_tokens"), CAP)
            self.assertEqual(
                control.pop("pairs_sha256"), result["C1-refit"]["pairs_sha256"]
            )
            self.assertEqual(
                candidate.pop("pairs_sha256"),
                result["C2-chunk"]["pairs_sha256"],
            )
            self.assertEqual(control, candidate)
            self.assertEqual(control["seed"], 499)

    def test_rejects_a_mismatched_manifest_digest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            whole, chunks, _ = screened_fixture(root)
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                apply(root, "0" * 64, whole, chunks, root / "filtered")


def screened_fixture(root):
    whole, chunks = root / "whole.jsonl", root / "chunks.jsonl"
    rows = [
        {
            "query": query,
            "document": {"id": str(index)},
            "negatives": [] if index == 2 else [{"id": "negative"}],
        }
        for index, query in enumerate(("keep", "drop", "keep", "drop"))
    ]
    write_jsonl(whole, rows)
    write_jsonl(
        chunks,
        (
            {**row, "document": {**row["document"], "prompt": "chunk"}}
            for row in rows
        ),
    )
    manifest, ledger = root / "after-dev.jsonl", root / "pair-counts.jsonl"
    write_jsonl(
        manifest, [{"query": key, "id": key} for key in ("drop", "keep")]
    )
    write_jsonl(
        ledger,
        [
            {"id": "drop", "pairs": 2, "explicit_negatives": 2},
            {"id": "keep", "pairs": 2, "explicit_negatives": 1},
        ],
    )
    digest = sha256(manifest)
    private_fixture(
        root / "dev-receipt.json",
        {
            "output_sha256": digest,
            "b_v4_sha256": sha256(whole),
            "training_pairs_sha256": sha256(chunks),
            "pair_counts_sha256": sha256(ledger),
        },
    )
    private_fixture(
        root / "coordinator-drops.json",
        {
            "input_sha256": digest,
            "drop_ids": ["drop", "drop"],
            "counts": {
                "input_rows": 2,
                "union_dropped": 1,
                "heldout_dropped": 0,
                "probe_dropped": 1,
            },
        },
    )
    return whole, chunks, digest


def private_fixture(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    path.chmod(0o600)


if __name__ == "__main__":
    unittest.main()
