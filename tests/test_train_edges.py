"""Check the training schedule, loss and order without a fit."""

import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from embedding import train
from tests import test_train


class TrainingTests(unittest.TestCase):
    def test_nonfinite_loss(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            train.contrastive_loss(
                torch.tensor([[float("nan")]]), torch.ones(1, 1), [0], [], 1
            )

    def test_warmup_and_decay(self):
        self.assertEqual(train.linear_lr(0, 2, 0), 1)
        config = {
            **test_train.CONFIG,
            "epochs": 2,
            "batch_size": 2,
            "warmup_fraction": 0.1,
        }
        params = Mock()
        params.parameters.return_value = [torch.zeros(1, requires_grad=True)]
        opt, schedule = train.optimization(params, config, 3)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.01)
        self.assertEqual(
            [schedule.lr_lambdas[0](step) for step in range(5)],
            [0, 1, 2 / 3, 1 / 3, 0],
        )

    def test_partial_batch_and_seed(self):
        rows = list(test_train.FitTests.rows[:3])
        config = {
            **test_train.CONFIG,
            "batch_size": 2,
            "stop_epoch": 1,
            "seed": 4,
        }
        with (
            patch.object(
                train.grad_cache,
                "cached_backward",
                side_effect=[torch.tensor(1.0), torch.tensor(4.0)],
            ),
            patch("builtins.print"),
        ):
            loss, _ = train.train_epoch(
                None, rows, train.known_documents(rows), config, Mock(), Mock()
            )
        self.assertEqual(loss, 2)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        model = Mock()
        model.parameters.return_value = [torch.zeros(1)]
        with (
            patch.object(train, "optimization", return_value=(None, None)),
            patch.object(train, "checkpoint", return_value="x"),
            patch.object(train, "train_epoch", return_value=(0, [])) as epoch,
        ):
            train.fit(SimpleNamespace(model=model), rows, root, config, {})
        ordered = [row["query"] for row in epoch.call_args.args[1]]
        expected = [r["query"] for r in rows]
        random.Random(4).shuffle(expected)
        self.assertEqual(ordered, expected)
