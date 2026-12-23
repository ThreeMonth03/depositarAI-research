"""Fine-tune the pinned text encoder on pairs of a query and a document.

The rows have the form of embedding.sources.row. `known` lists the IDs of all
documents that are or may be relevant to the query. None of them counts as a
negative for that query, and no copy of them does: a document of the same
family, or one with the same text, whatever its title is.
"""

import argparse
import hashlib
import json
import math
import os
import random
import time
import tomllib
from collections import defaultdict
from pathlib import Path

from embedding import catalog, grad_cache
from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from embedding.model import Encoder
from embedding.prompts import document_prompt, query_prompt

# The settings that docs/PROTOCOL.md fixes. Only an ablation may change them.
FIXED = {
    "epochs": 3,
    "document_tokens": 384,
    "weight_decay": 0.01,
    "warmup_fraction": 0.05,
}


def load_recipe(path):
    config = tomllib.loads(path.read_text(encoding="utf-8"))["training"]
    if config["stop_epoch"] not in range(1, config["epochs"] + 1):
        raise ValueError("stop_epoch must be one of the epochs")
    changed = [key for key, value in FIXED.items() if config[key] != value]
    if changed and not config.get("ablation", False):
        raise ValueError(f"only an ablation may change {', '.join(changed)}")
    return config


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def draw_negatives(rows, known, count, seed):
    """Keep up to `count` random negatives of each row for the whole fit.

    Those that the mask would take out of the loss aren't drawn.
    """
    rng = random.Random(seed)
    drawn = []
    for row in rows:
        hidden = known[query_prompt(row["query"])]
        usable = [doc for doc in row["negatives"] if doc["id"] not in hidden]
        chosen = rng.sample(usable, min(count, len(usable)))
        drawn.append({**row, "negatives": chosen})
    return drawn


def known_documents(rows):
    """Map each prompted query to all documents that may be relevant to it.

    A document that shares its family or its text with a known one is known.
    """
    marks = defaultdict(set)
    bearers = defaultdict(set)
    known = defaultdict(set)
    for row in rows:
        if row["document"]["id"] not in row["known"]:
            raise ValueError("a row doesn't list its own document as known")
        known[query_prompt(row["query"])].update(row["known"])
        for doc in (row["document"], *row["negatives"]):
            text = catalog.normalized(doc["text"])
            for mark in (("family", doc["family"]), ("text", text)):
                marks[doc["id"]].add(mark)
                bearers[mark].add(doc["id"])
    for keys in known.values():
        found = list(keys)
        while found:
            shared = marks.get(found.pop(), ())
            copies = set().union(*(bearers[mark] for mark in shared)) - keys
            keys |= copies
            found += copies
    return known


def batch_inputs(rows, known):
    """Return the prompts, the target of each query and the masked pairs."""
    queries = [query_prompt(row["query"]) for row in rows]
    targets = [
        (row["document"]["id"], document_prompt(row["document"]))
        for row in rows
    ]
    documents = dict.fromkeys(targets)
    for row in rows:
        for doc in row["negatives"]:
            documents.setdefault((doc["id"], document_prompt(doc)))
    position = {key: index for index, key in enumerate(documents)}
    labels = [position[target] for target in targets]
    blocked = [
        (i, index)
        for i, query in enumerate(queries)
        for (key, _), index in position.items()
        if index != labels[i] and key in known[query]
    ]
    return queries, [prompt for _, prompt in documents], labels, blocked


def contrastive_loss(queries, documents, labels, blocked, temperature):
    """Compute InfoNCE over all documents of the batch, without the masked."""
    import torch

    logits = queries @ documents.T / temperature
    if blocked:
        rows, columns = zip(*blocked, strict=True)
        logits[rows, columns] = -torch.inf
    targets = torch.tensor(labels, device=logits.device)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    if not torch.isfinite(loss):
        raise ValueError("the loss isn't finite")
    return loss


def linear_lr(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return step / warmup_steps
    return max(0, total_steps - step) / (total_steps - warmup_steps)


def optimization(model, config, row_count):
    """Return AdamW and a rate that falls to zero after all epochs."""
    import torch

    total = config["epochs"] * math.ceil(row_count / config["batch_size"])
    warmup = math.ceil(total * config["warmup_fraction"])
    if not 0 <= warmup < total:
        raise ValueError("the warm-up must end before the last step")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        foreach=False,
    )
    return optimizer, torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: linear_lr(step, total, warmup)
    )


def train_epoch(encoder, rows, known, config, optimizer, scheduler):
    """Take one step for each batch.

    Return the mean loss of the pairs and the seconds of each step.
    """
    total = 0.0
    seen = 0
    seconds = []
    for step, batch in enumerate(batches(rows, config["batch_size"]), 1):
        start = time.monotonic()
        queries, documents, labels, blocked = batch_inputs(batch, known)
        optimizer.zero_grad(set_to_none=True)
        loss = grad_cache.cached_backward(
            encoder,
            queries,
            documents,
            config,
            lambda qvecs, dvecs, labels=labels, blocked=blocked: (
                contrastive_loss(
                    qvecs, dvecs, labels, blocked, config["temperature"]
                )
            ),
        )
        optimizer.step()
        scheduler.step()
        total += len(batch) * loss.item()
        seen += len(batch)
        seconds.append(time.monotonic() - start)
        if step == 1 or step % 10 == 0:
            progress = {
                "pairs": seen,
                "mean_loss": total / seen,
                "pairs_per_second": seen / sum(seconds),
            }
            print(json.dumps(progress), flush=True)
    return total / seen, seconds


def checkpoint(encoder, output, epoch):
    from safetensors.torch import save_model

    weight = output / f"epoch-{epoch}.safetensors"
    temporary = weight.with_suffix(".tmp")
    save_model(encoder.model, str(temporary), metadata={"format": "pt"})
    temporary.replace(weight)
    return sha256(weight)


def fit(encoder, rows, output, config, identity):
    """Train up to the stopping epoch and save every epoch."""
    import torch

    if {param.dtype for param in encoder.model.parameters()} != {
        torch.float32
    }:
        raise ValueError("training requires FP32")
    known = known_documents(rows)
    order = draw_negatives(rows, known, config["negatives"], config["seed"])
    used = [len(row["negatives"]) for row in order]
    records = [
        {
            **identity,
            "epoch": 0,
            "pairs": len(rows),
            "negatives": sum(used),
            "queries_with_fewer_negatives": sum(
                count < config["negatives"] for count in used
            ),
        }
    ]
    path = output / "training-run.jsonl"
    write_jsonl(path, records)
    optimizer, scheduler = optimization(encoder.model, config, len(rows))
    rng = random.Random(config["seed"])
    encoder.model.train()
    for epoch in range(1, config["stop_epoch"] + 1):
        rng.shuffle(order)
        try:
            loss, seconds = train_epoch(
                encoder, order, known, config, optimizer, scheduler
            )
            digest = checkpoint(encoder, output, epoch)
        except BaseException as error:
            failure = {"failed_epoch": epoch, "error": type(error).__name__}
            write_jsonl(path, [*records, failure])
            raise
        records.append(
            {
                "epoch": epoch,
                "training_loss": loss,
                "seconds": sum(seconds),
                "step_seconds": [round(second, 3) for second in seconds],
                "peak_allocated_mib": torch.cuda.max_memory_allocated()
                / 2**20,
                "checkpoint_sha256": digest,
            }
        )
        write_jsonl(path, records)


def code_digest():
    """Hash the modules that decide what a fit does."""
    from embedding import model, prompts

    code = hashlib.sha256()
    for path in (
        __file__,
        catalog.__file__,
        grad_cache.__file__,
        model.__file__,
        prompts.__file__,
    ):
        code.update(Path(path).read_bytes())
    return code.hexdigest()


def main():
    import torch

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("model", type=Path, help="folder of the base model")
    parser.add_argument("output", type=Path, help="empty private folder")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_recipe(args.config)
    output = private_directory(args.output)
    if any(output.iterdir()):
        raise ValueError("choose an empty training run directory")
    if sha256(private_file(args.pairs)) != config["pairs_sha256"]:
        raise ValueError("training file checksum mismatch")
    rows = list(jsonl(args.pairs))
    if len(rows) != config["pairs"]:
        raise ValueError("training pair count mismatch")
    torch.manual_seed(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    identity = {
        "pairs_sha256": config["pairs_sha256"],
        "base_sha256": sha256(args.model / "model.safetensors"),
        "config_sha256": sha256(args.config),
        "code_sha256": code_digest(),
        "torch": torch.__version__,
        "config": config,
    }
    fit(Encoder(args.model, "cuda"), rows, output, config, identity)


if __name__ == "__main__":
    main()
