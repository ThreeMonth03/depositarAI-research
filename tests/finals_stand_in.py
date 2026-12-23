"""Stand in for Python in test_finals: only the scorer is the real one.

A model is a text file. Its vectors depend on that text and on the input.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from embedding.artifacts import sha256


def make_vectors(texts, weights, tokenizer, output, kind, batch):
    """Write vectors and the receipt that the scorer reads."""
    model = weights.read_text()
    rows = []
    for text in json.loads(texts.read_text()):
        seed = hashlib.sha256(f"{model} {text}".encode()).digest()
        rng = np.random.default_rng(list(seed))
        rows.append(rng.normal(size=8))
    vectors = np.array(rows, dtype=np.float32)
    np.save(output, vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
    receipt = {
        "format": kind,
        "batch": batch,
        "inputs_sha256": sha256(texts),
        "weights_sha256": sha256(weights),
        "vocabulary_sha256": sha256(tokenizer),
        "vectors_sha256": sha256(output),
    }
    path = output.with_suffix(".receipt.jsonl")
    path.write_text(json.dumps(receipt))
    for file in (output, path):
        file.chmod(0o600)


def main():
    if "-m" not in sys.argv:
        # The job asks where the packages are, for the CUDA libraries.
        print(os.environ["PACKAGES"])
        return
    if "embedding.score" in sys.argv:
        os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
    module, args = sys.argv[3], sys.argv[4:]
    with open(os.environ["CALLS"], "a", encoding="utf-8") as log:
        print(module, *args, file=log)
    if module == "embedding.export":
        crash = Path(os.environ["CRASH"])
        if crash.exists():
            crash.unlink()
            sys.exit(1)
        _, folder, output, _, name = args
        weights = Path(folder, "model.safetensors").read_text()
        Path(output).write_text(f"{weights} {name}")
    elif module == "embedding.retrieve":
        *files, _, batch = args[1:7]
        make_vectors(*map(Path, files), "q8_0", int(batch))
    else:
        texts, weights, base, output = map(Path, args[:4])
        make_vectors(
            texts, weights, base / "tokenizer.json", output, "fp32", 32
        )


if __name__ == "__main__":
    main()
