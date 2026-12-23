"""Export a checkpoint with the same GGUF tensor types as product PR #690.

The converter writes a name into the file. Without --name, it takes that of
the folder, and the same weights get another hash in another folder.
"""

import argparse
import runpy
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("llama_source", type=Path)
    parser.add_argument("checkpoint_folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    source = args.llama_source.resolve(strict=True)
    converter = source / "convert_hf_to_gguf.py"
    sys.path[:0] = [str(source), str(source / "gguf-py")]

    # Both come with the llama.cpp checkout.
    from conversion.gemma import (  # pyright: ignore[reportMissingImports]
        EmbeddingGemma2Model,
    )
    from gguf import (  # pyright: ignore[reportMissingImports]
        GGMLQuantizationType,
    )

    force = EmbeddingGemma2Model.tensor_force_quant

    def pinned_projection(self, name, new_name, bid, n_dims):
        # llama-quantize preserves this projection's input type.
        if new_name == "per_layer_model_proj.weight":
            return GGMLQuantizationType.BF16
        return force(self, name, new_name, bid, n_dims)

    EmbeddingGemma2Model.tensor_force_quant = pinned_projection
    sys.argv = [
        str(converter),
        str(args.checkpoint_folder),
        "--outtype",
        "f32",
        "--model-name",
        args.name,
        "--outfile",
        str(args.output),
    ]
    runpy.run_path(str(converter), run_name="__main__")


if __name__ == "__main__":
    main()
