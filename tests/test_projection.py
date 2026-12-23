"""Check the projection baseline with a few small vectors."""

import contextlib
import io
import json
import tempfile
import tomllib
import unittest
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from embedding.artifacts import jsonl, sha256
from embedding.projection import (
    Projection,
    apply,
    pair_texts,
    recipe,
    train,
)
from embedding.search import SPEC


def document(key):
    return {"id": key, "family": key, "title": key, "text": f"about {key}"}


ROWS = [
    {
        "query": f"where is {key}",
        "document": document(key),
        "negatives": [document(other)],
        "known": [key],
    }
    for key, other in zip("abcdefgh", "hgfedcba", strict=True)
]


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        queries, documents = pair_texts(ROWS)
        self.texts = [*queries, *documents]
        vectors = np.random.default_rng(1).normal(size=(len(self.texts), 6))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = vectors.astype(np.float32)
        cut = len(queries)
        self.frozen = {
            96: (queries, self.vectors[:cut]),
            384: (documents, self.vectors[cut:]),
        }
        self.spec = tomllib.loads(SPEC.read_text(encoding="utf-8"))

    def test_each_text_is_encoded_once(self):
        self.assertEqual(len(self.texts), len(set(self.texts)))
        self.assertEqual(len(self.texts), 2 * len(ROWS))

    def test_the_untrained_projection_is_the_base(self):
        projection = Projection(self.frozen)
        for limit, (texts, vectors) in self.frozen.items():
            made = projection.forward(texts, limit).detach()
            np.testing.assert_allclose(made, vectors, atol=1e-6)

    def test_a_text_has_only_the_limit_of_its_vector(self):
        texts, _ = self.frozen[96]
        with self.assertRaises(KeyError):
            Projection(self.frozen).forward(texts, 384)

    def test_the_settings_come_from_the_final_recipe(self):
        config = recipe(self.spec, "r01")
        self.assertEqual((config["epochs"], config["stop_epoch"]), (10, 10))
        self.assertEqual((config["weight_decay"], config["seed"]), (0, 1))
        for name in ("temperature", "negatives", "batch_size"):
            self.assertEqual(config[name], self.spec["recipes"]["r01"][name])

    def test_finished_vectors_equal_those_of_the_trained_matrix(self):
        source = self.root / "source.npy"
        np.save(source, self.vectors)
        receipt = {"inputs_sha256": "i", "vectors_sha256": sha256(source)}
        path = self.root / "source.receipt.jsonl"
        path.write_text(json.dumps(receipt))
        config = {**recipe(self.spec, "r01"), "learning_rate": 1e-2}
        with contextlib.redirect_stdout(io.StringIO()):
            train(ROWS, self.frozen, {"vectors": "v"}, config, self.root)
        start, *epochs = jsonl(self.root / "training-run.jsonl")
        self.assertEqual((start["vectors"], start["config"]), ("v", config))
        self.assertEqual(len(epochs), 10)
        losses = [epoch["training_loss"] for epoch in epochs]
        self.assertLess(losses[-1], losses[0])
        matrix = self.root / "epoch-10.safetensors"
        target = self.root / "made.npy"
        apply(matrix, source, target)
        trained = Projection(self.frozen)
        trained.model.load_state_dict(load_file(matrix))
        texts, _ = self.frozen[96]
        expected = trained.forward(texts, 96).detach()
        made = np.load(target)[: len(texts)]
        np.testing.assert_allclose(made, expected, atol=1e-6)
        self.assertGreater(np.abs(np.load(target) - self.vectors).max(), 0.01)
        (made,) = jsonl(self.root / "made.receipt.jsonl")
        self.assertEqual(
            made,
            {
                **receipt,
                "weights_sha256": sha256(matrix),
                "vectors_sha256": sha256(target),
            },
        )
        np.save(source, np.flip(self.vectors, axis=0))
        with self.assertRaisesRegex(ValueError, "doesn't match its receipt"):
            apply(matrix, source, target)


if __name__ == "__main__":
    unittest.main()
