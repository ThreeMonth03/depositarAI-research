"""Train a Phase 2 text encoder and check convergence before saving."""

import argparse
import json
import random
import time
import tomllib
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from embedding.model import Encoder, document_prompt, query_prompt

CONFIG = Path(__file__).with_name("phase2.toml")


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def batch_inputs(rows):
    queries = [row["query"] for row in rows]
    positives = [row["document"] for row in rows]
    documents = {doc["id"]: doc for doc in positives}
    for row in rows:
        for doc in row["negatives"]:
            documents.setdefault(doc["id"], doc)
    indices = {key: index for index, key in enumerate(documents)}
    labels = [indices[doc["id"]] for doc in positives]
    # Identical queries can have several known positives. Keep the paired
    # target, but exclude the other known positives from the denominator.
    blocked = [
        (i, label)
        for i, query in enumerate(queries)
        for j, label in enumerate(labels)
        if query == queries[j] and labels[i] != label
    ]
    return (
        [query_prompt(query) for query in queries],
        [document_prompt(doc) for doc in documents.values()],
        labels,
        blocked,
    )


def contrastive_loss(encoder, rows, config):
    import torch

    queries, documents, labels, blocked = batch_inputs(rows)
    qvecs = encoder.forward(queries, config["query_tokens"])
    dvecs = encoder.forward(documents, config["document_tokens"])
    logits = (qvecs @ dvecs.T) * config["logit_scale"]
    if blocked:
        queries_to_mask, documents_to_mask = zip(*blocked, strict=True)
        logits[queries_to_mask, documents_to_mask] = -torch.inf
    targets = torch.tensor(labels, dtype=torch.long, device=encoder.device)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite contrastive loss")
    return loss


def probe_loss(encoder, samples, config):
    import torch

    encoder.model.eval()
    with torch.inference_mode():
        losses = [
            contrastive_loss(encoder, batch, config).item()
            for batch in samples
        ]
    return sum(losses) / len(losses)


def checkpoint(encoder, output, epoch):
    from safetensors.torch import save_model

    weight = output / f"epoch-{epoch}.safetensors"
    temporary = weight.with_suffix(".tmp")
    save_model(encoder.model, str(temporary), metadata={"format": "pt"})
    temporary.replace(weight)
    return sha256(private_file(weight))


def optimize(encoder, rows, output, config, identity):
    import torch

    model = encoder.model
    if {param.dtype for param in model.parameters()} != {torch.float32}:
        raise ValueError("training requires FP32")
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"])
    order = list(rows)
    rng = random.Random(config["seed"])
    rng.shuffle(order)
    probe_size = config["probe_batches"] * config["batch_size"]
    probe = list(batches(order[:probe_size], config["batch_size"]))
    initial = probe_loss(encoder, probe, config)
    records = [{**identity, "epoch": 0, "probe_loss": initial}]
    write_jsonl(output / "training-run.jsonl", records)
    print(json.dumps(records[-1]), flush=True)
    for epoch in range(1, config["epochs"] + 1):
        rng.shuffle(order)
        model.train()
        start = time.monotonic()
        train_loss = train_epoch(encoder, order, optimizer, config)
        final = probe_loss(encoder, probe, config)
        record = {
            "epoch": epoch,
            "training_loss": train_loss,
            "probe_loss": final,
            "seconds": time.monotonic() - start,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }
        if epoch == 1 and final >= initial:
            records.append({**record, "status": "nonconvergent"})
            write_jsonl(output / "training-run.jsonl", records)
            raise RuntimeError("first-epoch loss did not fall")
        records.append(
            {**record, "checkpoint_sha256": checkpoint(encoder, output, epoch)}
        )
        write_jsonl(output / "training-run.jsonl", records)
        print(json.dumps(records[-1]), flush=True)


def train_epoch(encoder, rows, optimizer, config):
    start = time.monotonic()
    total_loss = 0.0
    seen = 0
    for step, batch in enumerate(batches(rows, config["batch_size"]), 1):
        optimizer.zero_grad(set_to_none=True)
        loss = contrastive_loss(encoder, batch, config)
        loss.backward()
        optimizer.step()
        total_loss += len(batch) * loss.item()
        seen += len(batch)
        if step % 100 == 0:
            print(
                json.dumps(
                    {
                        "pairs": seen,
                        "mean_loss": total_loss / seen,
                        "pairs_per_second": seen / (time.monotonic() - start),
                    }
                ),
                flush=True,
            )
    return total_loss / seen


def main():
    import os

    import torch

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))["training"]
    output = private_directory(args.output)
    if any(output.iterdir()):
        raise ValueError("choose an empty training run directory")
    pairs = private_file(args.pairs)
    data_hash = sha256(pairs)
    if data_hash != config["pairs_sha256"]:
        raise ValueError("training file checksum mismatch")
    rows = list(jsonl(pairs))
    if len(rows) != config["pairs"]:
        raise ValueError("training pair count mismatch")
    torch.manual_seed(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    encoder = Encoder(args.model, "cuda")
    identity = {
        "training_sha256": data_hash,
        "base_sha256": sha256(args.model / "model.safetensors"),
        "config_sha256": sha256(args.config),
        "train_sha256": sha256(Path(__file__)),
    }
    optimize(encoder, rows, output, config, identity)


if __name__ == "__main__":
    main()
