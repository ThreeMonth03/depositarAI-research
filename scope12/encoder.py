"""Load a frozen scope encoder for coordinator scoring."""

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
)
from scope12.data import LABELS
from scope12.model_io import PRODUCT_REVISION

MAX_TOKENS = 256


class Encoder:
    def __init__(self, folder, *, device="cpu"):
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.float32,
            attn_implementation="sdpa",
            num_labels=len(LABELS),
            use_safetensors=True,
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


def fingerprints(folder):
    return {
        path.name: sha256(private_file(path))
        for path in sorted(folder.iterdir())
        if path.is_file()
    }


def checked_encoder(work, receipt):
    model = private_directory(work / "model")
    if fingerprints(model) != receipt["model_files"]:
        raise ValueError("encoder files do not match their receipt")
    encoder = Encoder(model)
    encoder.model.eval()
    return encoder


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
