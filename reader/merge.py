"""Add the trained matrices to the weights of the model.

python -m reader.merge MODEL ADAPTER OUT writes a folder like MODEL. Files
that no training changes are links to those of MODEL. The converter of
llama.cpp reads the new folder.

The changed weights are in FP32, and the converter has to keep them so with
`--outtype f32`. The old weights are BF16 numbers. A change is often smaller
than half the step between two of these, and would vanish entirely.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

LAYERS = "model-layers.safetensors"
PREFIX = "base_model.model.model."
TEXT = "model.language_model."


def changes(adapter):
    """Return the two small matrices for each weight, and their factor."""
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config["use_rslora"] or config["use_dora"] or config["bias"] != "none":
        raise ValueError("this adapter isn't plain LoRA")
    held = load_file(adapter / "adapter_model.safetensors")
    found = {}
    for name, matrix in held.items():
        path, _, side = name.removesuffix(".weight").rpartition(".lora_")
        if side not in ("A", "B") or not path.startswith(PREFIX):
            raise ValueError(f"{name} has no place in the model")
        weight = f"{TEXT}{path.removeprefix(PREFIX)}.weight"
        found.setdefault(weight, {})[side] = matrix.float()
    return found, config["lora_alpha"] / config["r"]


def merged(folder, adapter):
    """Return all layers, each changed one in FP32."""
    small, factor = changes(adapter)
    layers = {}
    with safe_open(folder / LAYERS, "pt") as held:
        for name in held.keys():
            weight = held.get_tensor(name)
            if pair := small.pop(name, None):
                weight = weight.float() + factor * (pair["B"] @ pair["A"])
            layers[name] = weight.contiguous()
    if small:
        raise ValueError(f"the model has no {next(iter(small))}")
    return layers


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "adapter", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    args.out.mkdir(mode=0o700)
    for path in args.model.iterdir():
        if path.name != LAYERS:
            (args.out / path.name).symlink_to(path.resolve())
    save_file(merged(args.model, args.adapter), args.out / LAYERS)


if __name__ == "__main__":
    main()
