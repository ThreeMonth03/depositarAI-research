"""Export complete Ministral 3 text LoRA factors with llama.cpp b12532."""

import argparse
from pathlib import Path
import runpy
import subprocess
import sys

LLAMA_CPP_REVISION = "08c252e221759e0f69e80f0450b295c92d2344e1"
HF_ARCHITECTURE = "Mistral3ForConditionalGeneration"
SHAPES = {
    "attn_q": (4096, 4096),
    "attn_k": (4096, 1024),
    "attn_v": (4096, 1024),
    "attn_output": (4096, 4096),
    "ffn_gate": (4096, 14336),
    "ffn_up": (4096, 14336),
    "ffn_down": (14336, 4096),
}


def export(source, snapshot, adapter, target):
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != LLAMA_CPP_REVISION:
        raise ValueError("use the pinned llama.cpp converter")
    sys.path[:0] = [str(source), str(source / "gguf-py")]
    import conversion
    from conversion.mistral3 import Mistral3Model

    upstream_class = conversion.get_model_class

    def text_class(name, *args, **kwargs):
        # The multimodal wrapper delegates prepare_tensors to a different
        # instance, bypassing the LoRA export subclass's get_tensors method.
        if name != HF_ARCHITECTURE:
            raise ValueError(
                "the adapter must match the pinned Ministral base"
            )
        return Mistral3Model.Ministral3Model

    converter = source / "convert_lora_to_gguf.py"
    argv = sys.argv
    try:
        conversion.get_model_class = text_class
        sys.argv = [
            str(converter),
            "--base",
            str(snapshot),
            "--outtype",
            "f32",
            "--outfile",
            str(target),
            str(adapter),
        ]
        runpy.run_path(converter, run_name="__main__")
    finally:
        sys.argv = argv
        conversion.get_model_class = upstream_class


def verify_export(path):
    import gguf
    import numpy as np

    reader = gguf.GGUFReader(path)
    metadata = {
        "general.architecture": "mistral3",
        "general.type": "adapter",
        "adapter.type": "lora",
        "adapter.lora.alpha": 16.0,
    }
    for key, value in metadata.items():
        if reader.get_field(key).contents() != value:
            raise ValueError("unexpected GGUF adapter metadata")
    expected = {}
    for layer in range(34):
        for projection, (inp, out) in SHAPES.items():
            prefix = f"blk.{layer}.{projection}.weight"
            expected[f"{prefix}.lora_a"] = (inp, 16)
            expected[f"{prefix}.lora_b"] = (16, out)
    actual = {tensor.name: tuple(tensor.shape) for tensor in reader.tensors}
    if actual != expected:
        raise ValueError("incomplete or incompatible GGUF LoRA tensors")
    if not all(np.isfinite(tensor.data).all() for tensor in reader.tensors):
        raise ValueError("non-finite exported LoRA tensors")
    if not any(
        np.any(tensor.data)
        for tensor in reader.tensors
        if tensor.name.endswith(".lora_b")
    ):
        raise ValueError("the adapter has no learned update")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("llama_source", "snapshot", "adapter", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    tmp = args.output.with_suffix(".pending.gguf")
    export(args.llama_source.resolve(), args.snapshot, args.adapter, tmp)
    verify_export(tmp)
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
