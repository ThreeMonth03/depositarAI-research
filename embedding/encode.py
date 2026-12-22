"""Encode prompted texts with a full-precision checkpoint."""

import argparse
import os
from pathlib import Path

from embedding.artifacts import private_directory, sha256, write_jsonl
from embedding.model import Encoder
from embedding.retrieve import read_texts


def load(weights, base, device):
    """Load the base model, then the weights of a checkpoint if they differ."""
    from safetensors.torch import load_model

    encoder = Encoder(base, device)
    if sha256(weights) != sha256(base / "model.safetensors"):
        load_model(encoder.model, weights, device=device)
    return encoder


def encode(encoder, texts, batch):
    """Encode all tokens of each text, the short texts first."""
    import numpy as np

    lengths = [len(ids) for ids in encoder.tokenizer(texts)["input_ids"]]
    order = sorted(range(len(texts)), key=lengths.__getitem__)
    vectors = encoder.encode([texts[index] for index in order], None, batch)
    return vectors[np.argsort(order)]


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="JSON list of texts")
    parser.add_argument("weights", type=Path, help="checkpoint to encode with")
    parser.add_argument("base", type=Path, help="folder of the base model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    import numpy as np

    private_directory(args.output.absolute().parent)
    texts = read_texts(args.inputs)
    encoder = load(args.weights, args.base, args.device)
    np.save(args.output, encode(encoder, texts, args.batch))
    write_jsonl(
        args.output.with_suffix(".receipt.jsonl"),
        [
            {
                "device": args.device,
                "format": "fp32",
                "batch": args.batch,
                "inputs_sha256": sha256(args.inputs),
                "weights_sha256": sha256(args.weights),
                "tokenizer_sha256": sha256(args.base / "tokenizer.json"),
                "vectors_sha256": sha256(args.output),
                "rows": len(texts),
            }
        ],
    )


if __name__ == "__main__":
    main()
