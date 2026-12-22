"""Check the loss, the mask, the cached gradient and one small fit."""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from search.catalog.query import UnsafeQuery

from embedding import grad_cache
from embedding.arm_r import record_provenance
from embedding.artifacts import jsonl
from embedding.prompts import document_prompt, query_prompt
from embedding.retrieval import pair as built_pair
from embedding.retrieval import passage
from embedding.train import (
    FIXED,
    batch_inputs,
    contrastive_loss,
    draw_negatives,
    fit,
    known_documents,
    linear_lr,
    load_recipe,
)

CONFIG = {
    "epochs": 3,
    "stop_epoch": 3,
    "learning_rate": 0.01,
    "temperature": 0.05,
    "negatives": 1,
    "batch_size": 4,
    "microbatch_size": 2,
    "query_tokens": 8,
    "document_tokens": 12,
    "weight_decay": 0.01,
    "warmup_fraction": 0.05,
    "seed": 499,
}


def doc(key, text=None, family=None):
    text = text or f"text {key}"
    return {"id": key, "family": family or key, "title": "", "text": text}


def pair(query, document, *negatives, known=()):
    return {
        "query": query,
        "document": document,
        "negatives": list(negatives),
        "known": [document["id"], *known],
    }


class ToyEncoder:
    """Look up one vector for each text and apply dropout."""

    device = "cpu"

    def __init__(self, dropout=0.2):
        self.model = torch.nn.Sequential(
            torch.nn.Embedding(251, 4), torch.nn.Dropout(dropout)
        )

    def forward(self, texts, limit):
        hashes = [sum(text.encode()[-limit:]) % 251 for text in texts]
        return self.model(torch.tensor(hashes))


class PromptTests(unittest.TestCase):
    def test_exact_texts(self):
        self.assertEqual(
            query_prompt("Rainfall, 2020–2023 ＡＮＤ floods?"),
            "task: search result | query: Rainfall 2020 2023 and floods",
        )
        self.assertEqual(
            document_prompt(doc("1", "text")), "title: none | text: text"
        )
        titled = {"title": "Rain", "text": "a {title}"}
        self.assertEqual(
            document_prompt(titled), "title: Rain | text: a {title}"
        )
        self.assertEqual(
            query_prompt("Rain?", "query: {query}"), "query: Rain"
        )
        self.assertEqual(
            document_prompt(titled, "passage: {title}\n{text}"),
            "passage: Rain\na {title}",
        )

    def test_a_query_that_the_product_rejects_stops_the_program(self):
        with self.assertRaises(UnsafeQuery):
            query_prompt("word " * 65)


class MaskTests(unittest.TestCase):
    def test_no_possibly_relevant_document_is_a_negative(self):
        rows = [
            pair("rain", doc("a", "one"), doc("n"), known=["b"]),
            pair("wind", doc("a", "two"), doc("b")),
            pair("rain?", doc("c")),
        ]
        known = known_documents(rows)
        _, documents, labels, blocked = batch_inputs(rows, known)
        names = ["a one", "a two", "c", "n", "b"]
        self.assertEqual(len(documents), len(names))
        self.assertEqual(labels, [0, 1, 2])
        self.assertEqual(
            {(row, names[column]) for row, column in blocked},
            {
                # Another part of the same record, the list of the row, and
                # the document of another row with the same cleaned query.
                *((0, "a two"), (0, "b"), (0, "c")),
                (1, "a one"),
                *((2, "a one"), (2, "a two"), (2, "b")),
            },
        )

    def test_the_mask_covers_rows_outside_the_batch(self):
        rows = [pair("rain", doc("a")), pair("rain", doc("b"))]
        others = [pair("wind", doc("b"))]
        known = known_documents(rows + others)
        *_, blocked = batch_inputs([rows[0], others[0]], known)
        self.assertEqual(blocked, [(0, 1)])

    def test_the_mask_covers_copies_with_another_id(self):
        rows = [
            pair("rain", doc("a", "Heavy rain", "x"), doc("n")),
            pair(
                "wind",
                {**doc("b", "HEAVY  rain!"), "title": "Another title"},
                doc("c", family="x"),
            ),
            pair("snow", doc("d", family="b")),
        ]
        known = known_documents(rows)
        queries, _, _, blocked = batch_inputs(rows, known)
        # b has the text of a, c has the family of a, and d that of b.
        self.assertEqual(known[queries[0]], {"a", "b", "c", "d"})
        columns = ["a", "b", "d", "n", "c"]
        self.assertEqual(
            {(row, columns[column]) for row, column in blocked},
            {
                (row, other)
                for row, own in enumerate("abd")
                for other in set("abcd") - {own}
            },
        )

    def test_a_built_row_fits_the_trainer(self):
        row = built_pair(
            "en",
            "Where is the river?",
            passage("p", "Delta", "The river ends here."),
            ["p", "p2"],
            passage("n", "Desert", "No water."),
            "bm25",
        )
        record_provenance(row, "fixture", "credit")
        other = pair("sand", doc("fixture/en/p2"))
        known = known_documents([row, other])
        _, documents, labels, blocked = batch_inputs([row, other], known)
        self.assertEqual(labels, [0, 1])
        self.assertEqual(blocked, [(0, 1)])
        self.assertIn("title: Desert | text: No water.", documents)

    def test_a_row_must_know_its_own_document(self):
        row = {**pair("rain", doc("a")), "known": ["b"]}
        with self.assertRaisesRegex(ValueError, "own document"):
            known_documents([row])

    def test_negatives_are_drawn_once_with_the_seed(self):
        rows = [
            pair(f"q{i}", doc(f"d{i}"), *(doc(f"n{i}{j}") for j in range(i)))
            for i in range(5)
        ]
        known = known_documents(rows)
        drawn = draw_negatives(rows, known, 2, 1)
        self.assertEqual([len(r["negatives"]) for r in drawn], [0, 1, 2, 2, 2])
        self.assertEqual(drawn, draw_negatives(rows, known, 2, 1))
        self.assertNotEqual(drawn, draw_negatives(rows, known, 2, 2))
        for before, after in zip(rows, drawn, strict=True):
            for negative in after["negatives"]:
                self.assertIn(negative, before["negatives"])
        self.assertEqual(len(rows[4]["negatives"]), 4)

    def test_a_masked_negative_is_not_drawn(self):
        copy_of_a = doc("c", "text a")
        rows = [
            pair("rain", doc("a"), copy_of_a, doc("n")),
            pair("wind", doc("b"), doc("x"), known=["x"]),
        ]
        for seed in range(5):
            drawn = draw_negatives(rows, known_documents(rows), 1, seed)
            self.assertEqual(
                [[d["id"] for d in row["negatives"]] for row in drawn],
                [["n"], []],
            )


class LossTests(unittest.TestCase):
    def test_equals_the_written_out_formula(self):
        generator = torch.Generator().manual_seed(1)
        queries = torch.randn(3, 5, generator=generator, dtype=torch.float64)
        documents = torch.randn(6, 5, generator=generator, dtype=torch.float64)
        labels, blocked = [2, 0, 5], [(0, 1), (0, 5), (2, 0)]
        expected = 0.0
        for row, target in enumerate(labels):
            scores = {
                column: math.exp(float(queries[row] @ documents[column]) / 0.5)
                for column in range(6)
                if (row, column) not in blocked
            }
            expected -= math.log(scores[target] / sum(scores.values())) / 3
        loss = contrastive_loss(queries, documents, labels, blocked, 0.5)
        self.assertAlmostEqual(loss.item(), expected, places=12)

    def test_cached_gradient_equals_the_direct_gradient(self):
        encoder = ToyEncoder()
        reference = copy.deepcopy(encoder)
        queries = ["aaa", "bbb", "ccc"]
        documents = ["ddd", "eee", "fff", "ggg", "hhh"]

        def objective(qvecs, dvecs):
            return contrastive_loss(qvecs, dvecs, [0, 1, 2], [(0, 2)], 0.05)

        def direct(texts, limit):
            return torch.cat(
                [
                    reference.forward(texts[i : i + 2], limit)
                    for i in range(0, len(texts), 2)
                ]
            )

        torch.manual_seed(11)
        full = objective(direct(queries, 8), direct(documents, 12))
        full.backward()
        torch.manual_seed(11)
        cached = grad_cache.cached_backward(
            encoder, queries, documents, CONFIG, objective
        )
        torch.testing.assert_close(cached, full)
        torch.testing.assert_close(
            encoder.model[0].weight.grad, reference.model[0].weight.grad
        )


class FitTests(unittest.TestCase):
    rows = tuple(
        pair(
            f"query {i}",
            doc(f"d{i}", "ABCDEFGHIJ"[i]),
            doc(f"n{i}", "KLMNOPQRST"[i]),
        )
        for i in range(10)
    )

    def run_fit(self, folder, rows=rows, **changes):
        torch.manual_seed(0)
        output = Path(folder)
        encoder = ToyEncoder(dropout=0)
        fit(encoder, list(rows), output, {**CONFIG, **changes}, {})
        return list(jsonl(output / "training-run.jsonl"))

    def test_rate_rises_in_the_warmup_and_then_falls_to_zero(self):
        rates = [linear_lr(step, 20, 5) for step in range(21)]
        self.assertEqual(rates[:6], [0, 0.2, 0.4, 0.6, 0.8, 1])
        self.assertEqual(rates[5:], sorted(rates[5:], reverse=True))
        self.assertAlmostEqual(rates[10], 10 / 15)
        self.assertEqual(rates[20], 0)

    def test_stopping_early_gives_the_same_first_checkpoint(self):
        with (
            tempfile.TemporaryDirectory() as one,
            tempfile.TemporaryDirectory() as all_epochs,
            tempfile.TemporaryDirectory() as other,
        ):
            early = self.run_fit(one, stop_epoch=1)
            full = self.run_fit(all_epochs)
            short = self.run_fit(other, epochs=1, stop_epoch=1)
            self.assertFalse((Path(one) / "epoch-2.safetensors").exists())
        self.assertEqual([record["epoch"] for record in early], [0, 1])
        self.assertEqual([record["epoch"] for record in full], [0, 1, 2, 3])
        first = early[1]["checkpoint_sha256"]
        self.assertEqual(first, full[1]["checkpoint_sha256"])
        # A fit planned for one epoch lets the rate fall faster.
        self.assertNotEqual(first, short[1]["checkpoint_sha256"])

    def test_the_loss_falls_and_the_record_counts_negatives(self):
        with tempfile.TemporaryDirectory() as folder:
            records = self.run_fit(
                folder, negatives=2, learning_rate=0.5, temperature=1
            )
        self.assertEqual(records[0]["negatives"], 10)
        self.assertEqual(records[0]["queries_with_fewer_negatives"], 10)
        self.assertLess(
            records[3]["training_loss"], records[1]["training_loss"] / 2
        )

    def test_the_record_leaves_out_masked_negatives(self):
        hidden = [{**row, "known": ["n0", *row["known"]]} for row in self.rows]
        with tempfile.TemporaryDirectory() as folder:
            start, *_ = self.run_fit(folder, hidden, stop_epoch=1)
        self.assertEqual(start["negatives"], 9)
        self.assertEqual(start["queries_with_fewer_negatives"], 1)

    def test_the_time_of_an_epoch_leaves_out_the_checkpoint(self):
        def wait(seconds, result=None):
            clock[0] += seconds
            return clock[0] if result is None else result

        clock = [0]
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("embedding.train.checkpoint", lambda *_: wait(1000, "0")),
            patch("embedding.train.time.monotonic", lambda: wait(1)),
        ):
            records = self.run_fit(folder)
        for record in records[1:]:
            self.assertLess(record["seconds"], 10)
            self.assertEqual(len(record["step_seconds"]), 3)

    def test_a_crash_in_the_first_epoch_is_recorded(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("embedding.train.train_epoch", side_effect=MemoryError),
        ):
            with self.assertRaises(MemoryError):
                self.run_fit(folder)
            start, end = jsonl(Path(folder) / "training-run.jsonl")
        self.assertEqual(start["pairs"], 10)
        self.assertEqual(end, {"failed_epoch": 1, "error": "MemoryError"})

    def test_only_an_ablation_may_leave_the_protocol(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "recipe.toml"

            def load(**changes):
                values = {**FIXED, "stop_epoch": 1, **changes}
                lines = [
                    f"{key} = {json.dumps(v)}" for key, v in values.items()
                ]
                path.write_text("[training]\n" + "\n".join(lines))
                return load_recipe(path)

            self.assertEqual(load()["epochs"], 3)
            for changes in ({"epochs": 1}, {"document_tokens": 32}):
                with self.assertRaisesRegex(ValueError, "only an ablation"):
                    load(**changes)
                self.assertTrue(load(**changes, ablation=True))
            self.assertTrue(load(ablation=True))
            with self.assertRaisesRegex(ValueError, "stop_epoch"):
                load(stop_epoch=4)


if __name__ == "__main__":
    unittest.main()
