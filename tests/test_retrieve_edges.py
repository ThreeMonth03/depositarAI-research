"""Use invented token IDs and response rows without starting a server."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from embedding import retrieve


class RetrievalTests(unittest.TestCase):
    def test_response_order_and_normalization(self):
        encoder = retrieve.LlamaEncoder.__new__(retrieve.LlamaEncoder)

        def row(i, a, b):
            return {"index": i, "embedding": [a, b] + [0] * 766}

        rows = [row(1, 0, 2), row(0, 3, 4)]
        encoder.request = Mock(return_value={"data": rows})
        got = encoder.batch([[1], [2]])
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_allclose(got[:, :2], [[0.6, 0.8], [0, 1]])
        for bad in (row(1, 1, 1), row(0, 0, 0), row(0, float("inf"), 0)):
            encoder.request.return_value = {"data": [bad, row(1, 1, 0)]}
            with self.assertRaises(ValueError):
                encoder.batch([[1], [2]])

    def test_cpu_arguments(self):
        args = SimpleNamespace(
            server=["server"], weights="w", device="cpu", batch=1, port=123
        )
        command = retrieve.llama_command(args)
        for key, value in (
            ("--device", "none"),
            ("--n-gpu-layers", "0"),
            ("--pooling", "mean"),
            ("--ctx-size", "2048"),
        ):
            self.assertEqual(command[command.index(key) + 1], value)

    def test_inputs_and_original_order(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "texts"
        for text in ("[]", '[" "]'):
            path.write_text(text)
            path.chmod(0o600)
            with self.assertRaisesRegex(ValueError, "nonempty"):
                retrieve.read_texts(path)
        model = Mock()
        model.tokenizer.encode_batch.return_value = [
            SimpleNamespace(ids=[i] * i) for i in (3, 1, 2)
        ]
        model.batch.side_effect = lambda rows: [[r[0]] * 768 for r in rows]
        args = SimpleNamespace(
            output=root / "out.npy", batch=2, device="cpu", query_latency=False
        )
        with (
            patch.object(retrieve, "wait_for_cpu_window"),
            patch("builtins.print"),
        ):
            retrieve.vectorize(model, ["c", "a", "b"], args)
        self.assertEqual(
            [call.args[0] for call in model.batch.call_args_list],
            [[[1], [2, 2]], [[3, 3, 3]]],
        )
        self.assertEqual(np.load(args.output)[:, 0].tolist(), [3, 1, 2])
