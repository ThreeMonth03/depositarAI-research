"""Encode prompted texts with a full-precision checkpoint."""

import argparse
import os
import tomllib
from pathlib import Path

from embedding.artifacts import private_directory, sha256, write_jsonl
from embedding.model import Encoder
from embedding.retrieve import read_texts

SETTINGS = Path(__file__).with_name("round2.toml")
# After padding. A limit of 8,192 isn't faster on a GTX 1080 Ti.
MOST_TOKENS = 4096


def load(weights, base, device, other=None):
    """Load the base model, then the weights of a checkpoint if they differ."""
    from safetensors.torch import load_model

    encoder = Encoder(base, device, other)
    if sha256(weights) != sha256(base / "model.safetensors"):
        load_model(encoder.model, weights, device=device)
    return encoder


def batches(lengths, batch):
    """Cut sorted lengths into parts of limited count and padded size."""
    start = 0
    for end in range(1, len(lengths) + 1):
        if (
            end == len(lengths)
            or end - start == batch
            or (end - start + 1) * lengths[end] > MOST_TOKENS
        ):
            yield slice(start, end)
            start = end


def encode(encoder, texts, batch, limit=None):
    """Encode each text up to a token limit, the short texts first."""
    import numpy as np

    lengths = [len(ids) for ids in encoder.tokenizer(texts)["input_ids"]]
    order = sorted(range(len(texts)), key=lengths.__getitem__)
    ordered = [texts[index] for index in order]
    vectors = np.concatenate(
        [
            encoder.encode(ordered[part], limit, batch)
            for part in batches(sorted(lengths), batch)
        ]
    )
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
    parser.add_argument("--limit", type=int, help="most tokens of a text")
    parser.add_argument(
        "--baseline",
        choices=("similar", "larger"),
        help="another model from round2.toml, in place of the base model",
    )
    args = parser.parse_args()
    import numpy as np

    other = (
        args.baseline
        and tomllib.loads(SETTINGS.read_text("utf-8"))["baselines"][
            args.baseline
        ]
    )
    private_directory(args.output.absolute().parent)
    texts = read_texts(args.inputs)
    encoder = load(args.weights, args.base, args.device, other)
    np.save(args.output, encode(encoder, texts, args.batch, args.limit))
    write_jsonl(
        args.output.with_suffix(".receipt.jsonl"),
        [
            {
                "device": args.device,
                "format": "fp32",
                "batch": args.batch,
                "most_tokens": MOST_TOKENS,
                "limit": args.limit,
                "inputs_sha256": sha256(args.inputs),
                "weights_sha256": sha256(args.weights),
                "vocabulary_sha256": sha256(args.base / "tokenizer.json"),
                "vectors_sha256": sha256(args.output),
                "rows": len(texts),
            }
        ],
    )


if __name__ == "__main__":
    main()
