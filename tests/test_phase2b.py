"""Exercise split isolation and true large-batch training on fixtures."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from embedding import grad_cache
from embedding.probe_sources import (
    Query,
    beir_data,
    sample_splits,
    span_data,
)
from embedding.retrieval import passage
from embedding.split_probe import bootstrap_gap, build_cases, rank_gold
from embedding.train import (
    batch_inputs,
    batches,
    embedding_loss,
    linear_lr,
    training_backward,
)

TRAINING = {
    "optimizer": "adamw",
    "microbatch_size": 2,
    "query_tokens": 8,
    "document_tokens": 12,
    "logit_scale": 20,
}


class ProbeTests(unittest.TestCase):
    def test_exact_cross_split_duplicates_are_removed_from_train(self):
        gold = frozenset({"red"})
        train = [Query("1", "SHARED?", gold), Query("2", "unique", gold)]
        dev = [Query("3", "Shared", gold)]
        first, second = sample_splits(train, dev, 499, 300)
        self.assertEqual([q.key for q in first], ["2"])
        self.assertEqual([q.key for q in second], ["3"])

    def test_beir_nq_keeps_distinct_release_ids_in_shared_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{i}.zip" for i in range(2)]
            for path, split in zip(paths, ("train", "test"), strict=True):
                with ZipFile(path, "w") as archive:
                    archive.writestr(
                        "fixture/queries.jsonl",
                        json.dumps({"_id": split, "text": f"Find {split}"}),
                    )
                    archive.writestr(
                        "fixture/corpus.jsonl",
                        json.dumps({"_id": "0", "title": "", "text": split}),
                    )
                    archive.writestr(
                        f"fixture/qrels/{split}.tsv",
                        f"query-id\tcorpus-id\tscore\n{split}\t0\t1\n",
                    )
            queries, docs = beir_data(paths, "test", 499, 300)
        self.assertEqual(queries[0][0].positives, {"train/0"})
        self.assertEqual(queries[1][0].positives, {"heldout/0"})
        self.assertEqual(set(docs), {"train/0", "heldout/0"})

    def test_span_questions_point_to_the_passage_of_their_split(self):
        def release(question, answer):
            passages = [
                {
                    "id": "p1",
                    "context": "The survey began in May.",
                    "qas": [
                        {
                            "id": question,
                            "question": question,
                            "answers": [{"text": answer}],
                        }
                    ],
                }
            ]
            return json.dumps(
                {"data": [{"title": "Survey", "paragraphs": passages}]}
            )

        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("train", "dev")]
            paths[0].write_text(release("When?", "May"), encoding="utf-8")
            paths[1].write_text(release("Which month?", "May"), "utf-8")
            (train, dev), docs = span_data(paths, "drcd", 499, 300)
        self.assertEqual(train[0].positives, {"train/p1"})
        self.assertEqual(dev[0].positives, {"dev/p1"})
        self.assertEqual(dev[0].answers, {"may"})
        self.assertEqual(set(docs), {"train/p1", "dev/p1"})

    def test_candidates_from_other_split_and_no_second_known_positive(self):
        docs = {
            "1": passage("1", "Shared map", "Gold"),
            "2": passage("2", "Second target", "Also gold"),
            "3": passage("3", "Other article", "Distractor"),
        }
        train = [Query("left", "Example", frozenset({"1", "2"}))]
        held = [
            Query("right", "Other", frozenset({"2"})),
            Query("extra", "Elsewhere", frozenset({"3"})),
        ]
        _, first = build_cases(
            (train, held),
            docs,
            "en",
            {"seed": 499, "document_characters": 100, "distractors": 1},
        )
        self.assertEqual(len(first[0]["candidates"]), 2)
        self.assertIn(first[0]["target"], {"1", "2"})
        self.assertIn("3", first[0]["candidates"])

    def test_rank_and_independent_interval(self):
        import numpy as np

        docs = [{"id": "1"}, {"id": "2"}]
        cases = [
            {"split": "train", "target": "1", "candidates": ["1", "2"]},
            {"split": "heldout", "target": "1", "candidates": ["1", "2"]},
        ]
        scores = rank_gold(cases, docs, np.eye(2), np.eye(2))
        summary = bootstrap_gap(scores, 100, 499)
        self.assertEqual(summary["recall@1"]["interval_95"], [1.0, 1.0])
        self.assertEqual(summary["mrr@10"]["delta"], 0.5)

    def test_resamples_public_splits_independently(self):
        ranks = [(1.0, 1.0), (0.0, 0.5)]
        scores = {"train": ranks, "heldout": ranks}
        summary = bootstrap_gap(scores, 1000, 499)
        self.assertEqual(summary["recall@1"]["delta"], 0.0)
        self.assertEqual(summary["recall@1"]["interval_95"], [-1.0, 1.0])


class RecipeTests(unittest.TestCase):
    def test_learning_rate_schedule_uses_both_epochs(self):
        self.assertEqual(linear_lr(0, 284, 15), 0)
        self.assertEqual(linear_lr(3, 284, 15), 0.2)
        self.assertEqual(linear_lr(15, 284, 15), 1)
        self.assertGreater(linear_lr(142, 284, 15), linear_lr(283, 284, 15))
        self.assertEqual(linear_lr(284, 284, 15), 0)

    def test_cached_gradient_matches_full_objective_with_dropout(self):
        import torch

        class ToyEncoder:
            device = "cpu"

            def __init__(self):
                self.model = torch.nn.Sequential(
                    torch.nn.Embedding(251, 4), torch.nn.Dropout(0.2)
                )

            def forward(self, texts, limit):
                return self.model(
                    torch.tensor(
                        [sum(text.encode()[:limit]) % 251 for text in texts]
                    )
                )

        encoder = ToyEncoder()
        reference = copy.deepcopy(encoder)
        q = ["aaa", "bbb", "ccc"]
        d = ["ddd", "eee", "fff", "ggg", "hhh"]
        labels, blocked = [0, 1, 2], [(0, 2)]

        def objective(queries, docs):
            return embedding_loss(queries, docs, labels, blocked, TRAINING)

        torch.manual_seed(11)
        full_q = torch.cat([reference.forward(x, 8) for x in batches(q, 2)])
        full_d = torch.cat([reference.forward(x, 12) for x in batches(d, 2)])
        full = objective(full_q, full_d)
        full.backward()
        rng_after = torch.get_rng_state()
        torch.manual_seed(11)
        cached = grad_cache.cached_backward(encoder, q, d, TRAINING, objective)
        torch.testing.assert_close(cached, full)
        torch.testing.assert_close(torch.get_rng_state(), rng_after)
        torch.testing.assert_close(
            encoder.model[0].weight.grad, reference.model[0].weight.grad
        )

    def test_mined_negatives_contribute_across_microbatches(self):
        import torch

        class ToyEncoder:
            device = "cpu"

            def __init__(self):
                self.vector = torch.nn.Parameter(torch.arange(48.0) / 47)

            def forward(self, texts, limit):
                indices = [sum(text.encode()[:limit]) % 44 for text in texts]
                return torch.stack([self.vector[i : i + 4] for i in indices])

        rows = [
            {
                "query": f"query {i}",
                "document": passage(f"p{i}", chr(65 + i), "fixture"),
                "negatives": [passage(f"n{i}", chr(75 + i), "other")],
            }
            for i in range(5)
        ]
        encoder = ToyEncoder()
        queries, docs, labels, blocked = batch_inputs(rows)
        self.assertEqual(len(docs), 10)
        full = embedding_loss(
            encoder.forward(queries, 8),
            encoder.forward(docs, 12),
            labels,
            blocked,
            TRAINING,
        )
        full.backward()
        full_grad = encoder.vector.grad.detach().clone()
        encoder.vector.grad = None
        cached = training_backward(encoder, rows, TRAINING)
        torch.testing.assert_close(cached, full)
        torch.testing.assert_close(encoder.vector.grad, full_grad)
