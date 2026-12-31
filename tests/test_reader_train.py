"""The training loop, the loss and the merge, on a tiny model."""

import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import load_file, save_file
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from reader import merge, train
from reader.loss import answer_loss, explicit_masks
from reader.settings import TRAINING

SMALL = {
    "vocab_size": 64,
    "vocab_size_per_layer_input": 64,
    "hidden_size": 16,
    "hidden_size_per_layer_input": 4,
    "intermediate_size": 32,
    "num_hidden_layers": 6,
    "num_kv_shared_layers": 2,
    "layer_types": ["sliding_attention", "full_attention"] * 3,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "sliding_window": 8,
    "attn_implementation": "sdpa",
}


def tiny():
    torch.manual_seed(1)
    return Gemma4ForCausalLM(Gemma4TextConfig(**SMALL)).float()


class LossTests(unittest.TestCase):
    def test_the_loss_and_its_gradients_are_those_of_transformers(self):
        model = tiny()
        tokens = torch.randint(5, 64, (24,))
        labels = tokens.clone()
        labels[:-6] = -100
        plain = model(
            input_ids=tokens[None], labels=labels[None], use_cache=False
        ).loss
        plain.backward()
        want = {
            name: weight.grad.clone()
            for name, weight in model.named_parameters()
            if weight.grad is not None
        }
        model.zero_grad()
        ours = answer_loss(model, tokens, 6)
        ours.backward()
        self.assertAlmostEqual(plain.item(), ours.item(), places=5)
        for name, weight in model.named_parameters():
            if name in want:
                close = torch.allclose(
                    weight.grad, want[name], rtol=1e-3, atol=1e-5
                )
                self.assertTrue(close, name)

    def test_the_masks_let_no_place_look_ahead(self):
        masks = explicit_masks(4, 2, "cpu")
        whole, near = (masks[name][0, 0].int().tolist() for name in masks)
        self.assertEqual([1, 1, 1, 0], whole[2])
        self.assertEqual([0, 1, 1, 0], near[2])


class RunTests(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rng = torch.Generator().manual_seed(2)
        self.examples = [
            (torch.randint(5, 64, (12,), generator=rng).tolist(), 4)
            for _ in range(5)
        ]
        self.enterContext(mock.patch.dict(TRAINING, batch=2, save=1))

    def run_of(self, folder, rate=1e-2, of=("data", "weights")):
        out = self.out / folder
        out.mkdir(exist_ok=True)
        model = tiny()
        model.save_pretrained = mock.Mock()
        return train.Run(
            model, self.examples, out, epochs=2, seed=3, rate=rate, of=of
        )

    def test_a_run_goes_on_where_it_stopped(self):
        whole = self.run_of("whole")
        whole.finish()
        self.run_of("parts").finish(2)
        again = self.run_of("parts")
        again.resume()
        self.assertEqual(2, again.step)
        again.finish()
        for name, weight in whole.weights.items():
            self.assertTrue(torch.equal(weight, again.weights[name]), name)
        log = (self.out / "parts" / "log.jsonl").read_text().splitlines()
        self.assertEqual([1, 2, 3, 4, 5], [json.loads(x)["step"] for x in log])
        self.assertLess(
            json.loads(log[-1])["loss"], json.loads(log[0])["loss"]
        )

    def test_a_run_goes_on_only_with_its_own_data_and_choices(self):
        self.run_of("run").finish(1)
        for other in ({"rate": 1e-3}, {"of": ("other", "weights")}):
            with self.assertRaisesRegex(ValueError, "something else"):
                self.run_of("run", **other).resume()

    def test_the_identity_has_the_order_and_the_weights(self):
        file = self.out / "file"
        file.write_bytes(b"weights")
        here = train.identity(self.examples, file)
        self.assertEqual(here, train.identity(list(self.examples), file))
        turned = train.identity([*reversed(self.examples)], file)
        self.assertNotEqual(here, turned)
        file.write_bytes(b"others")
        self.assertNotEqual(here, train.identity(self.examples, file))

    def test_a_stop_between_two_saves(self):
        """The log has no step twice, and the adapter is never an old one."""
        with mock.patch.dict(TRAINING, save=2):
            first = self.run_of("run")
            with (
                mock.patch.object(first, "save", side_effect=[None, OSError]),
                self.assertRaises(OSError),
            ):
                first.finish(4)
            first.save()
            first.model.save_pretrained.assert_not_called()
            log = self.out / "run" / "log.jsonl"
            log.write_text(log.read_text() + '{"step": 5}\n')
            again = self.run_of("run")
            again.resume()
            again.finish(4)
        again.model.save_pretrained.assert_called_once()
        steps = [json.loads(x)["step"] for x in log.read_text().splitlines()]
        self.assertEqual([1, 2, 3, 4], steps)

    def test_the_command_trains_on_the_file_of_turns(self):
        model = tiny()
        model.save_pretrained = mock.Mock()
        turns = self.out / "turns.jsonl"
        turns.write_text('{"system": "a", "user": "b", "reply": "c"}\n' * 4)
        argv = ["train", "model", "file", str(turns), str(self.out / "run")]
        with (
            mock.patch("sys.argv", [*argv, "--steps", "1"]),
            mock.patch.object(train, "Tokenizer"),
            mock.patch.object(train, "example", lambda *_: ([5, 6, 7, 8], 2)),
            mock.patch("reader.model.load"),
            mock.patch("reader.model.with_lora", lambda _: model),
            mock.patch.object(train, "identity", lambda *_: ["data"]),
        ):
            train.main()
        state = torch.load(self.out / "run" / "state.pt", weights_only=True)
        self.assertEqual(1, state["step"])

    def test_every_example_comes_once_in_each_epoch(self):
        places = train.order(5, 2, 1)
        self.assertEqual(list(range(5)), sorted(places[:5]))
        self.assertEqual(list(range(5)), sorted(places[5:]))

    def test_the_rate_rises_and_falls(self):
        rates = [train.rate(step, 100, 0.5) for step in range(100)]
        self.assertEqual(0.5, max(rates))
        self.assertLess(rates[0], rates[4])
        self.assertLess(rates[-1], rates[50])

    def test_the_text_of_an_example_is_that_of_the_server(self):
        texts = []

        class Letters:
            def encode(self, text, add_special_tokens):
                texts.append((text, add_special_tokens))
                return types.SimpleNamespace(ids=list(text.encode()))

        turn = {"system": "Read.\n", "user": "{}", "reply": '{"a":1}'}
        tokens, answer = train.example(Letters(), turn)
        self.assertEqual(
            (
                "<bos><|turn>system\nRead.<turn|>\n"
                "<|turn>user\n{}<turn|>\n<|turn>model\n",
                False,
            ),
            texts[0],
        )
        self.assertEqual(b'{"a":1}<turn|>\n', bytes(tokens[-answer:]))


class MergeTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model, self.adapter = folder / "model", folder / "adapter"
        self.out = folder / "out"
        self.model.mkdir()
        self.adapter.mkdir()
        self.name = "model.language_model.layers.0.mlp.up_proj.weight"
        rest = "model.language_model.norm.weight"
        self.layers = {
            self.name: torch.ones(3, 2, dtype=torch.bfloat16),
            rest: torch.ones(2, dtype=torch.bfloat16),
        }
        save_file(self.layers, self.model / merge.LAYERS)
        (self.model / "config.json").write_text("{}")
        self.config = {
            "r": 1,
            "lora_alpha": 2,
            "bias": "none",
            "use_rslora": False,
            "use_dora": False,
        }
        self.path = "base_model.model.model.layers.0.mlp.up_proj"
        self.write()

    def write(self):
        path = self.adapter / "adapter_config.json"
        path.write_text(json.dumps(self.config))
        matrices = {
            f"{self.path}.lora_A.weight": torch.tensor([[1.0, 2.0]]),
            f"{self.path}.lora_B.weight": torch.tensor([[1.0], [0.0], [2.0]]),
        }
        save_file(matrices, self.adapter / "adapter_model.safetensors")

    def test_the_change_is_added(self):
        argv = ["merge", *map(str, (self.model, self.adapter, self.out))]
        with mock.patch("sys.argv", argv):
            merge.main()
        torch.set_grad_enabled(True)
        found = load_file(self.out / merge.LAYERS)
        self.assertEqual(torch.float32, found[self.name].dtype)
        self.assertEqual(
            [[3.0, 5.0], [1.0, 1.0], [5.0, 9.0]], found[self.name].tolist()
        )
        self.assertEqual("{}", (self.out / "config.json").read_text())

    def test_a_small_change_survives(self):
        """The step after 1.0 is 0.008 in BF16, where 1.001 becomes 1.0."""
        self.config["lora_alpha"] = 0.001
        self.write()
        found = merge.merged(self.model, self.adapter)[self.name]
        torch.set_grad_enabled(True)
        self.assertAlmostEqual(1.001, found[0, 0].item(), places=5)

    def test_the_merged_model_computes_like_base_and_adapter(self):
        """Before the quantisation, both give the same logits."""
        model, rng = tiny(), torch.Generator().manual_seed(5)
        base = model.state_dict()
        torch.set_grad_enabled(False)
        self.addCleanup(torch.set_grad_enabled, True)
        kept = {
            merge.TEXT + name.removeprefix("model."): weight.clone()
            for name, weight in base.items()
            if name.startswith("model.")
        }
        save_file(kept, self.model / merge.LAYERS)
        matrices = {}
        for name, part in model.named_modules():
            if not name.endswith(("_proj",)) or "layers." not in name:
                continue
            down = torch.randn(2, part.in_features, generator=rng)
            up = torch.randn(part.out_features, 2, generator=rng) / 9
            path = f"base_model.model.{name}"
            matrices[f"{path}.lora_A.weight"] = down
            matrices[f"{path}.lora_B.weight"] = up
            part.register_forward_hook(
                lambda _, given, out, down=down, up=up: (
                    out + 0.5 * (given[0] @ down.T @ up.T)
                )
            )
        self.config |= {"r": 2, "lora_alpha": 1}
        self.write()
        save_file(matrices, self.adapter / "adapter_model.safetensors")
        tokens = torch.randint(5, 64, (1, 20), generator=rng)
        want = model(input_ids=tokens, use_cache=False).logits
        found = merge.merged(self.model, self.adapter)
        other = tiny()
        plain = other(input_ids=tokens, use_cache=False).logits
        other.load_state_dict(
            {
                "model." + name.removeprefix(merge.TEXT): weight
                for name, weight in found.items()
            },
            strict=False,
        )
        got = other(input_ids=tokens, use_cache=False).logits
        self.assertFalse(torch.allclose(want, plain, atol=1e-2))
        self.assertTrue(torch.allclose(want, got, atol=1e-4))

    def test_an_adapter_of_another_kind_is_refused(self):
        self.config["use_dora"] = True
        self.write()
        with self.assertRaisesRegex(ValueError, "plain LoRA"):
            merge.changes(self.adapter)

    def test_a_matrix_without_a_place_is_refused(self):
        self.path = "base_model.model.model.layers.9.mlp.up_proj"
        self.write()
        with self.assertRaisesRegex(ValueError, "the model has no"):
            merge.merged(self.model, self.adapter)


if __name__ == "__main__":
    unittest.main()
