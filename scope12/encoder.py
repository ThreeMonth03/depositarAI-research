"""Fit and calibrate an option (b) first-turn encoder classifier."""

import argparse
from collections import Counter
from itertools import batched
import json
import os
from pathlib import Path
import random

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from reranker.mining import product_cpu, product_window
from scope12.cascade import locked_threshold, paired_counts, Prediction
from scope12.data import LABELS
from scope12.label import read_progress
from scope12.model_io import PRODUCT_REVISION
from scope12.train import partition, SEED

MAX_TOKENS = 256
BATCH = 16
EPOCHS = 4
LEARNING_RATE = 0.00003


def export_split(args):
    from search.model_policy import SCOPE_MODEL_DIGEST

    bundle = private_directory(args.bundle)
    work = private_directory(args.work)
    (source,) = jsonl(private_file(bundle / "train-receipt.json"))
    prepared = private_file(bundle / "prepared.jsonl")
    if sha256(prepared) != source["data_sha256"]:
        raise ValueError("the prepared data must match the screened fit")
    rows = list(jsonl(prepared))
    teacher = read_progress(
        bundle / "teacher.jsonl",
        source["screened_sha256"],
        SCOPE_MODEL_DIGEST,
    )
    fit, cal = partition(rows)
    write_jsonl(
        work / "fit.jsonl",
        ({"query": rows[i]["query"], "label": rows[i]["label"]} for i in fit),
    )
    write_jsonl(
        work / "calibration.jsonl",
        (
            {
                "query": rows[i]["query"],
                "label": rows[i]["label"],
                "baseline": teacher[rows[i]["id"]]["decision"],
            }
            for i in cal
        ),
    )
    return {
        "fit_sha256": sha256(work / "fit.jsonl"),
        "calibration_sha256": sha256(work / "calibration.jsonl"),
    }


class Encoder:
    def __init__(self, folder, *, pretrained=False, device="cpu"):
        import torch
        from transformers import AutoModelForSequenceClassification
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        v4_bin = pretrained and (folder / "pytorch_model.bin").is_file()
        self.model = AutoModelForSequenceClassification.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.float32,
            attn_implementation="sdpa",
            num_labels=len(LABELS),
            use_safetensors=not v4_bin,
            weights_only=True,
        ).to(device)
        self.device = device

    def tokens(self, queries):
        return self.tokenizer(
            queries,
            padding=True,
            truncation=True,
            max_length=MAX_TOKENS,
            return_tensors="pt",
        ).to(self.device)

    def predict(self, queries):
        import torch

        with torch.inference_mode():
            logits = self.model(**self.tokens(queries)).logits
            scores, indices = logits.softmax(dim=1).max(dim=1)
        if not scores.isfinite().all():
            raise ValueError("nonfinite encoder confidence")
        return [
            (LABELS[index], score)
            for index, score in zip(
                indices.tolist(), scores.tolist(), strict=True
            )
        ]


def fit_encoder(encoder, rows):
    import torch

    encoder.model.get_input_embeddings().requires_grad_(False)
    parameters = [p for p in encoder.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE)
    rng = random.Random(SEED)
    losses = []
    encoder.model.train()
    for _ in range(EPOCHS):
        rng.shuffle(rows)
        epoch_losses = []
        for batch in batched(rows, BATCH):
            if encoder.device == "cpu":
                product_window()
            optimizer.zero_grad(set_to_none=True)
            inputs = encoder.tokens([row["query"] for row in batch])
            target = torch.tensor(
                [LABELS.index(row["label"]) for row in batch],
                device=encoder.device,
            )
            loss = encoder.model(**inputs, labels=target).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, max_norm=1.0, error_if_nonfinite=True
            )
            optimizer.step()
            epoch_losses.append(loss.item())
        losses.append(sum(epoch_losses) / len(epoch_losses))
        print(
            json.dumps({"epoch": len(losses), "loss": losses[-1]}), flush=True
        )
    return losses


def fingerprints(folder):
    return {
        path.name: sha256(private_file(path))
        for path in sorted(folder.iterdir())
        if path.is_file()
    }


def fit(args):
    import torch

    source = private_directory(args.source)
    source_hashes = fingerprints(source)
    work = private_directory(args.work)
    data = private_file(args.data)
    if sha256(data) != args.digest:
        raise ValueError("fit set digest mismatch")
    rows = list(jsonl(data))
    torch.manual_seed(SEED)
    encoder = Encoder(source, pretrained=True, device=args.device)
    losses = fit_encoder(encoder, rows)
    model = work / "model"
    model.mkdir(mode=0o700)
    encoder.model.save_pretrained(model)
    encoder.tokenizer.save_pretrained(model)
    for path in model.iterdir():
        path.chmod(0o600)
    report = {
        "arm": args.arm,
        "source_sha256": source_hashes,
        "fit_sha256": args.digest,
        "fit_counts": dict(Counter(row["label"] for row in rows)),
        "float": "float32",
        "device": args.device,
        "seed": SEED,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "max_tokens": MAX_TOKENS,
        "epoch_losses": losses,
        "weights_sha256": sha256(model / "model.safetensors"),
        "model_files": fingerprints(model),
    }
    write_jsonl(work / "fit-receipt.json", [report])
    return report


def checked_encoder(work, receipt):
    model = private_directory(work / "model")
    if fingerprints(model) != receipt["model_files"]:
        raise ValueError("encoder files do not match their receipt")
    encoder = Encoder(model)
    encoder.model.eval()
    return encoder


def calibrate(args):
    work = private_directory(args.work)
    (fit_receipt,) = jsonl(private_file(work / "fit-receipt.json"))
    calibration = private_file(args.data)
    if sha256(calibration) != args.digest:
        raise ValueError("calibration set digest mismatch")
    encoder = checked_encoder(work, fit_receipt)
    predictions = []
    for rows in batched(jsonl(calibration), BATCH):
        choices = encoder.predict([row["query"] for row in rows])
        predictions.extend(
            Prediction(row["label"], row["baseline"], label, confidence)
            for row, (label, confidence) in zip(rows, choices, strict=True)
        )
    threshold = locked_threshold(predictions)
    report = {
        **fit_receipt,
        "calibration_sha256": args.digest,
        "product_revision": PRODUCT_REVISION,
        "threshold": threshold,
        "calibration": paired_counts(predictions, threshold),
    }
    write_jsonl(work / "encoder-receipt.json", [report])
    return report


def load_encoder(work):
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    (receipt,) = jsonl(private_file(work / "encoder-receipt.json"))
    threshold = receipt["threshold"]
    if (
        receipt["product_revision"] != PRODUCT_REVISION
        or not (0 <= threshold <= 1 or threshold == 2.0)
        or receipt["weights_sha256"]
        != receipt["model_files"]["model.safetensors"]
    ):
        raise ValueError("invalid locked encoder")
    return checked_encoder(work, receipt), receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--bundle", type=Path, required=True)
    training = commands.add_parser("fit")
    training.add_argument("--source", type=Path, required=True)
    training.add_argument(
        "--arm", choices=("mmbert-small", "eurobert-210m"), required=True
    )
    training.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    calibration = commands.add_parser("calibrate")
    for command in (training, calibration):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--digest", required=True)
    for command in (export, training, calibration):
        command.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "fit" and args.device == "cuda":
        import torch

        if torch.cuda.device_count() != 1 or (
            torch.cuda.get_device_capability() != (6, 1)
        ):
            raise ValueError("expected the locked research Pascal GPU")
    else:
        product_cpu(4)
    if args.command != "export":
        import torch

        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
    dispatch = {"export": export_split, "fit": fit, "calibrate": calibrate}
    print(json.dumps(dispatch[args.command](args), sort_keys=True))


if __name__ == "__main__":
    main()
