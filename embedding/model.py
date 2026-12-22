"""Load the pinned text encoder and encode prompted texts."""

from typing import Any

from embedding.artifacts import settings, sha256


class Encoder:
    """Hold the base model of the study, or another one with its own hash."""

    pooling = "mean"

    def __init__(self, path, device, other=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        expected = other["sha256"] if other else settings()["model_sha256"]
        if sha256(path / "model.safetensors") != expected:
            raise ValueError("base model checksum mismatch")
        # The base model also reads images and sound. Only its text part loads.
        parts: dict[str, Any] = {"vision_config": None, "audio_config": None}
        if other:
            parts = {}
            self.pooling = other["pooling"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self.device = device
        self.model = (
            AutoModel.from_pretrained(
                path,
                dtype=torch.float32,
                local_files_only=True,
                trust_remote_code=False,
                attn_implementation="sdpa",
                use_kernels=False,
                **parts,
            )
            .to(device)
            .eval()
        )

    def forward(self, texts, limit):
        """Return unit vectors. A limit of None keeps all tokens."""
        from torch.nn.functional import normalize

        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=limit is not None,
            max_length=limit,
            return_tensors="pt",
        ).to(self.device)
        hidden = self.model(**inputs).last_hidden_state
        mask = inputs["attention_mask"]
        if self.pooling == "last":
            # The count stops growing at the last token, on either side.
            last = mask.cumsum(1).argmax(1)
            vectors = hidden[range(len(texts)), last]
        else:
            mask = mask.unsqueeze(-1)
            vectors = (hidden * mask).sum(1) / mask.sum(1)
        return normalize(vectors, dim=1)

    def encode(self, texts, limit, batch=24):
        import torch

        with torch.inference_mode():
            return torch.cat(
                [
                    self.forward(texts[start : start + batch], limit).cpu()
                    for start in range(0, len(texts), batch)
                ]
            ).numpy()
