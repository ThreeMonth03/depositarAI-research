"""Time FP32 contrastive optimization over a 500-pair Arm B slice."""

import argparse
import itertools
import json
import time
from pathlib import Path

from embedding.artifacts import jsonl, private_file, sample_key, sha256
from embedding.model import Encoder, document_prompt, query_prompt


def optimize(encoder, rows, seconds):
    import torch

    model = encoder.model.train()
    if {param.dtype for param in model.parameters()} != {torch.float32}:
        raise ValueError("smoke requires FP32")
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-5)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.monotonic()
    count = 0
    for item in itertools.cycle(rows):
        optimizer.zero_grad(set_to_none=True)
        query = encoder.forward([query_prompt(item["query"])], 48)
        documents = encoder.forward(
            [
                document_prompt(doc)
                for doc in [item["document"], *item["negatives"]]
            ],
            192,
        )
        scores = (query @ documents.T) * 20
        loss = torch.nn.functional.cross_entropy(
            scores,
            torch.zeros(1, dtype=torch.long, device="cuda"),
        )
        if not torch.isfinite(loss):
            raise ValueError("FP32 smoke loss is not finite")
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        count += 1
        elapsed = time.monotonic() - start
        if elapsed >= seconds:
            return {
                "seconds": elapsed,
                "pairs": count,
                "pairs_per_second": count / elapsed,
                "peak_allocated_mib": torch.cuda.max_memory_allocated()
                / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    rows = sorted(
        (row for row in jsonl(private_file(args.pairs)) if row["negatives"]),
        key=lambda item: sample_key(item["query"]),
    )[:500]
    if len(rows) != 500:
        raise ValueError("smoke requires 500 mined pairs")
    summary = optimize(Encoder(args.model, "cuda"), rows, 600)
    summary.update(slice_pairs=len(rows), training_sha256=sha256(args.pairs))
    summary["slice_negatives"] = sum(len(row["negatives"]) for row in rows)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
