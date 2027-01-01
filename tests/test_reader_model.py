"""The download of the text part, and the model that a GGUF file holds."""

import contextlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from gguf import (
    MODEL_ARCH,
    GGMLQuantizationType,
    GGUFWriter,
    get_tensor_name_map,
)
from safetensors.torch import load_file, save
from test_reader_train import SMALL, tiny
from transformers import Gemma4Config

from reader import blocks, checkpoint
from reader.loss import answer_loss
from reader.model import load
from reader.settings import BASE


class Response(io.BytesIO):
    status = 206


class Remote:
    """A server with the files of a small checkpoint."""

    def __init__(self, files):
        self.files, self.asked = files, []

    def __call__(self, call, **_options):
        address = call if isinstance(call, str) else call.full_url
        data = self.files[address.rpartition("/")[2]]
        if isinstance(call, str):
            return Response(data)
        spans = re.findall(r"\d+", call.get_header("Range"))
        first, last = map(int, spans)
        self.asked.append((first, last))
        return Response(data[first : last + 1])


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = tiny()
        config = Gemma4Config(text_config=SMALL)
        weights = {
            name.replace("model.", checkpoint.TEXT, 1): weight.contiguous()
            for name, weight in self.model.state_dict().items()
            if name != "lm_head.weight" and "embed_scale" not in name
        }
        weights = {
            k: v.clone() for k, v in weights.items() if "inv_freq" not in k
        }
        other = {"model.vision_tower.weight": torch.ones(3)}
        files = dict.fromkeys(checkpoint.FOLDER, b"{}")
        files["config.json"] = config.to_json_string().encode()
        files[BASE["file"]] = save(weights | other)
        files[BASE["unused"]] = save({"unused": torch.ones(2)})
        self.remote = Remote(files)
        self.enterContext(
            mock.patch.object(
                checkpoint.urllib.request, "urlopen", self.remote
            )
        )
        self.weights = weights

    def fetch(self):
        shown = io.StringIO()
        with (
            mock.patch("sys.argv", ["checkpoint", str(self.folder)]),
            contextlib.redirect_stdout(shown),
        ):
            checkpoint.main()
        return shown.getvalue()

    def test_only_the_text_part_arrives(self):
        self.fetch()
        found = {}
        for stem in ("model-tables", "model-layers", "model-unused"):
            found |= load_file(self.folder / f"{stem}.safetensors")
        self.assertEqual({*self.weights, "unused"}, set(found))
        for name, weight in self.weights.items():
            self.assertTrue(torch.equal(weight, found[name]), name)
        path = self.folder / "model.safetensors.index.json"
        places = json.loads(path.read_text())["weight_map"]
        self.assertEqual(
            "model-tables.safetensors", places[checkpoint.TABLES[0]]
        )

    def test_a_second_run_asks_only_for_headers(self):
        self.fetch()
        self.remote.asked.clear()
        self.assertEqual("", self.fetch())
        self.assertEqual(4, len(self.remote.asked))

    def test_a_short_answer_is_refused(self):
        with (
            mock.patch.object(Response, "status", 200),
            self.assertRaisesRegex(OSError, "asked range"),
        ):
            checkpoint.read_bytes(BASE["file"], 0, 8)


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = Gemma4Config(text_config=SMALL)
        (self.folder / "config.json").write_text(config.to_json_string())
        self.file, self.model = self.folder / "tiny.gguf", tiny()

    def write(self, but=""):
        """Write the tiny model as llama.cpp would, without rounding."""
        layers = self.model.config.num_hidden_layers
        known = get_tensor_name_map(MODEL_ARCH.GEMMA4, layers)
        file = GGUFWriter(self.file, "gemma4")
        for name, weight in self.model.state_dict().items():
            stem = known.get_name(name, (".weight",)) or but
            stem = stem.removesuffix(".weight")
            if name != "lm_head.weight" and stem != but:
                file.add_tensor(f"{stem}.weight", weight.float().numpy())
        file.write_header_to_file()
        file.write_kv_data_to_file()
        file.write_tensors_to_file()
        file.close()

    def test_the_model_has_the_loss_of_the_original(self):
        self.write()
        found = load(self.folder, self.file, "cpu")
        tokens = torch.randint(5, 64, (20,))
        with torch.no_grad():
            want = answer_loss(self.model, tokens, 5)
            got = answer_loss(found, tokens, 5)
        self.assertAlmostEqual(want.item(), got.item(), places=5)

    def test_a_missing_weight_is_named(self):
        self.write(but="output_norm")
        with self.assertRaisesRegex(ValueError, "has no model.norm"):
            load(self.folder, self.file, "cpu")


class BlockTests(unittest.TestCase):
    def tensor(self, kind, size, rows=4, columns=512):
        """Return blocks with random numbers and scales, but small steps."""
        rng = np.random.default_rng(1)
        count = rows * columns // blocks.SUPER
        data = rng.integers(0, 256, (count, size), dtype=np.uint8)
        steps = rng.uniform(0.01, 0.02, (count, 2)).astype(np.float16)
        if kind == GGMLQuantizationType.Q4_K:
            data[:, :4] = steps.view(np.uint8)
        else:
            data[:, -2:] = steps[:, :1].copy().view(np.uint8)
        return SimpleNamespace(
            name="blk.0.ffn_up.weight",
            shape=np.array([columns, rows]),
            tensor_type=kind,
            data=data.reshape(rows, -1),
        )

    def test_the_layer_computes_with_the_weights_of_llama_cpp(self):
        kinds = GGMLQuantizationType.Q4_K, GGMLQuantizationType.Q6_K
        for kind, size in zip(kinds, (144, 210), strict=True):
            one = self.tensor(kind, size)
            want, found = blocks.dense(one), blocks.layer(one)
            self.assertTrue(torch.equal(want, found.dense()), kind)
            given = torch.randn(3, 512, requires_grad=True)
            made = found(given)
            self.assertTrue(torch.allclose(given @ want.T, made))
            made.sum().backward()
            self.assertIsNotNone(given.grad)
            self.assertTrue(
                torch.allclose(want.sum(0).expand(3, -1), given.grad)
            )

    def test_a_block_with_parts_of_two_rows_is_refused(self):
        one = self.tensor(GGMLQuantizationType.Q4_K, 144, 4, 128)
        with self.assertRaisesRegex(ValueError, "parts of two rows"):
            blocks.layer(one)


if __name__ == "__main__":
    unittest.main()
