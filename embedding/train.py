"""Train a Phase 2 text encoder and check convergence before saving."""

import argparse
import json
import math
import random
import time
import tomllib
from pathlib import Path

from embedding import grad_cache
from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from embedding.model import Encoder
from embedding.prompts import document_prompt, query_prompt

CONFIG = Path(__file__).with_name("phase2.toml")


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def training_document_key(doc):
    return doc["id"], doc.get("prompt")


def batch_inputs(rows):
    queries = [row["query"] for row in rows]
    positives = [row["document"] for row in rows]
    documents = {training_document_key(doc): doc for doc in positives}
    for row in rows:
        for doc in row["negatives"]:
            documents.setdefault(training_document_key(doc), doc)
    indices = {key: index for index, key in enumerate(documents)}
    labels = [indices[training_document_key(doc)] for doc in positives]
    # Identical queries can have several known positives. Keep the paired
    # target and mask alternate chunks of each known positive document.
    known = {}
    for query, doc in zip(queries, positives, strict=True):
        known.setdefault(query, set()).add(doc["id"])
    blocked = [
        (i, index)
        for i, query in enumerate(queries)
        for index, (doc_id, _) in enumerate(documents)
        if index != labels[i] and doc_id in known[query]
    ]
    return (
        [query_prompt(query) for query in queries],
        [
            doc.get("prompt") or document_prompt(doc)
            for doc in documents.values()
        ],
        labels,
        blocked,
    )


def contrastive_loss(encoder, rows, config):
    queries, documents, labels, blocked = batch_inputs(rows)
    qvecs = encoder.forward(queries, config["query_tokens"])
    dvecs = encoder.forward(documents, config["document_tokens"])
    return embedding_loss(qvecs, dvecs, labels, blocked, config)


def embedding_loss(qvecs, dvecs, labels, blocked, config):
    import torch

    logits = (qvecs @ dvecs.T) * config["logit_scale"]
    if blocked:
        queries_to_mask, documents_to_mask = zip(*blocked, strict=True)
        logits[queries_to_mask, documents_to_mask] = -torch.inf
    targets = torch.tensor(labels, dtype=torch.long, device=qvecs.device)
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


def linear_lr(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return step / warmup_steps
    return max(0, total_steps - step) / (total_steps - warmup_steps)


def optimization_schedule(model, config, row_count):
    import torch

    rate = config["learning_rate"]
    if config.get("optimizer", "sgd") == "sgd":
        return torch.optim.SGD(model.parameters(), lr=rate), None
    if config["optimizer"] != "adamw" or config["microbatch_size"] < 1:
        raise ValueError("invalid cached optimizer configuration")
    total_steps = config["epochs"] * math.ceil(
        row_count / config["batch_size"]
    )
    warmup = math.ceil(total_steps * config["warmup_fraction"])
    if not 0 <= warmup < total_steps:
        raise ValueError("warmup must end before the last optimizer step")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=rate,
        weight_decay=config["weight_decay"],
        foreach=False,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: linear_lr(step, total_steps, warmup)
    )
    return optimizer, scheduler


def training_backward(encoder, rows, config):
    if config.get("optimizer") != "adamw":
        loss = contrastive_loss(encoder, rows, config)
        loss.backward()
        return loss.detach()
    queries, documents, labels, blocked = batch_inputs(rows)

    def objective(qvecs, dvecs):
        return embedding_loss(qvecs, dvecs, labels, blocked, config)

    return grad_cache.cached_backward(
        encoder, queries, documents, config, objective
    )


def optimize(encoder, rows, output, config, identity):
    import torch

    model = encoder.model
    if {param.dtype for param in model.parameters()} != {torch.float32}:
        raise ValueError("training requires FP32")
    optimizer, scheduler = optimization_schedule(model, config, len(rows))
    order = list(rows)
    rng = random.Random(config["seed"])
    rng.shuffle(order)
    probe_batch = config.get("probe_batch_size", config["batch_size"])
    probe_size = config["probe_batches"] * probe_batch
    probe = list(batches(order[:probe_size], probe_batch))
    initial = probe_loss(encoder, probe, config)
    records = [{**identity, "epoch": 0, "probe_loss": initial}]
    write_jsonl(output / "training-run.jsonl", records)
    print(json.dumps(records[-1]), flush=True)
    for epoch in range(1, config["epochs"] + 1):
        rng.shuffle(order)
        model.train()
        start = time.monotonic()
        train_loss = train_epoch(encoder, order, optimizer, config, scheduler)
        if scheduler is not None:
            optimizer.zero_grad(set_to_none=True)
        final = probe_loss(encoder, probe, config)
        record = {
            "epoch": epoch,
            "training_loss": train_loss,
            "probe_loss": final,
            "seconds": time.monotonic() - start,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }
        if scheduler is None and epoch == 1 and final >= initial:
            records.append({**record, "status": "nonconvergent"})
            write_jsonl(output / "training-run.jsonl", records)
            raise RuntimeError("first-epoch loss did not fall")
        records.append(
            {**record, "checkpoint_sha256": checkpoint(encoder, output, epoch)}
        )
        write_jsonl(output / "training-run.jsonl", records)
        print(json.dumps(records[-1]), flush=True)


def train_epoch(encoder, rows, optimizer, config, scheduler=None):
    start = time.monotonic()
    total_loss = 0.0
    seen = 0
    for step, batch in enumerate(batches(rows, config["batch_size"]), 1):
        optimizer.zero_grad(set_to_none=True)
        loss = training_backward(encoder, batch, config)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += len(batch) * loss.item()
        seen += len(batch)
        interval = 10 if scheduler is not None else 100
        if step == 1 and scheduler is not None or step % interval == 0:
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
    if config.get("optimizer") == "adamw":
        identity.update(
            grad_cache_sha256=sha256(Path(grad_cache.__file__)),
            effective_batch=config["batch_size"],
            microbatch=config["microbatch_size"],
        )
    optimize(encoder, rows, output, config, identity)


if __name__ == "__main__":
    main()
