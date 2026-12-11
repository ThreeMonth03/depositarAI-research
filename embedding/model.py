"""Load the pinned text encoder and its retrieval prompts."""

from embedding.artifacts import settings, sha256


class Encoder:
    def __init__(self, path, device):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if sha256(path / "model.safetensors") != settings()["model_sha256"]:
            raise ValueError("base model checksum mismatch")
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
                vision_config=None,
                audio_config=None,
            )
            .to(device)
            .eval()
        )

    def forward(self, texts, limit):
        from torch.nn.functional import normalize

        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=limit,
            return_tensors="pt",
        ).to(self.device)
        hidden = self.model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        return normalize((hidden * mask).sum(1) / mask.sum(1), dim=1)

    def encode(self, texts, limit, batch=24):
        import torch

        with torch.inference_mode():
            return torch.cat(
                [
                    self.forward(texts[start : start + batch], limit).cpu()
                    for start in range(0, len(texts), batch)
                ]
            ).numpy()


def query_prompt(query):
    return f"task: search result | query: {query}"


def document_prompt(doc):
    return f"title: {doc['title'] or 'none'} | text: {doc['text']}"
