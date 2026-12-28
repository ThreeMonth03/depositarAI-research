"""Check padded batch limits and the receipt with a stand-in encoder."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from embedding import encode
from embedding.artifacts import sha256


class EncodingTests(unittest.TestCase):
    def test_padded_and_count_limits(self):
        self.assertEqual(
            list(encode.batches([1, 2049], 4)), [slice(0, 1), slice(1, 2)]
        )
        self.assertEqual(
            list(encode.batches([1, 2048, 2049], 4)),
            [slice(0, 2), slice(2, 3)],
        )
        self.assertEqual(
            list(encode.batches([1, 2, 3], 2)), [slice(0, 2), slice(2, 3)]
        )

    def test_order_and_cut(self):
        stand_in = Mock()
        stand_in.tokenizer.return_value = {
            "input_ids": [[0] * i for i in (3, 1, 2)]
        }
        stand_in.encode.side_effect = lambda texts, limit, batch: np.array(
            [[len(t), limit, batch] for t in texts]
        )
        made = encode.encode(stand_in, ["abc", "a", "ab"], 2, 96)
        self.assertEqual(
            stand_in.encode.call_args_list[0].args, (["a", "ab"], 96, 2)
        )
        self.assertEqual(made.tolist(), [[3, 96, 2], [1, 96, 2], [2, 96, 2]])

    def test_checkpoint_and_receipt(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        weights, inputs, target = (
            root / "checkpoint",
            root / "texts",
            root / "out.npy",
        )
        for p in (
            weights,
            root / "model.safetensors",
            root / "tokenizer.json",
            inputs,
        ):
            p.write_text(p.name)
        inputs.write_text('["abc"]')
        inputs.chmod(0o600)
        with (
            patch.object(encode, "Encoder") as constructor,
            patch("safetensors.torch.load_model") as load,
        ):
            encode.load(weights, root, "cpu")
            load.assert_called_once_with(
                constructor.return_value.model, weights, device="cpu"
            )
        args = [
            "encode",
            str(inputs),
            str(weights),
            str(root),
            str(target),
            "--device",
            "cpu",
        ]
        with (
            patch("sys.argv", args),
            patch.object(encode, "load"),
            patch.object(encode, "encode", return_value=np.eye(1)),
        ):
            encode.main()
        receipt = json.loads(target.with_suffix(".receipt.jsonl").read_text())
        for name, p in (
            ("inputs", inputs),
            ("weights", weights),
            ("vocabulary", root / "tokenizer.json"),
            ("vectors", target),
        ):
            self.assertEqual(receipt[name + "_sha256"], sha256(p))
