"""Score pairs as the product does, and put a small update on the model."""

import math
from itertools import batched

from embedding.artifacts import sha256
from reranker.settings import FIT, MODEL

DIGITS = 4  # The product rounds each score.


def verify(path, names):
    """Refuse a file of the model that isn't the pinned one."""
    if any(sha256(path / name) != MODEL["files"][name] for name in names):
        raise ValueError("unexpected shipping snapshot")


def load_tokenizer(path):
    """Load what cuts texts into tokens. This runs no code of the snapshot."""
    from transformers import TokenizersBackend

    verify(path, [name for name in MODEL["files"] if "token" in name])
    # As in the product. AutoTokenizer would ask for the snapshot's own code.
    return TokenizersBackend.from_pretrained(path, local_files_only=True)


def visible(tokenizer, query, passage):
    """Return the part of a passage that the model sees with this query.

    The model reads a limited number of tokens. A character that it would
    see only in part is left out, too.

    :raises ValueError: if the query leaves no room, or no cut helps.
    """
    head = MODEL["prompt"].format(query=query, passage="")
    while True:
        found = tokenizer(head + passage, return_offsets_mapping=True)
        hidden = found["offset_mapping"][MODEL["tokens"] :]
        if not hidden:
            return passage
        end = min(start for start, _ in hidden) - len(head)
        if not 0 < end < len(passage):
            raise ValueError("no part of the passage fits after the query")
        # The shorter text can fall into other tokens, so look again.
        passage = passage[:end]


def load(path, device):
    """Verify every file before allowing the snapshot's local Python code."""
    import torch
    from transformers import AutoModelForSequenceClassification

    if {p.name for p in path.iterdir()} != MODEL["files"].keys():
        raise ValueError("unexpected shipping snapshot")
    verify(path, MODEL["files"])
    tokenizer = load_tokenizer(path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        num_labels=1,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.float32,
        attn_implementation="eager",
        # Training would otherwise fetch a kernel from the network and stop.
        use_kernels=False,
        use_safetensors=True,
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    return model.to(device).eval(), tokenizer


def logits(model, tokenizer, pairs):
    """Keep one scalar for each query with its passage, in input order."""
    prompts = [
        MODEL["prompt"].format(query=query, passage=passage)
        for query, passage in pairs
    ]
    batch = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=MODEL["tokens"],
        return_tensors="pt",
    ).to(next(model.parameters()).device)
    values = model(**batch, use_cache=False).logits.reshape(-1)
    if values.numel() != len(prompts):
        raise ValueError("expected one score for each pair")
    return values


def predict(model, tokenizer, pairs):
    """Return the scores as the product does, with few digits.

    Its order follows these rounded scores, so two of them can be equal.
    """
    import torch

    scores = []
    with torch.inference_mode():
        for part in batched(pairs, 4):
            scores.extend(logits(model, tokenizer, part).tolist())
    if not all(map(math.isfinite, scores)):
        raise ValueError("nonfinite logits")
    return [round(score, DIGITS) for score in scores]


def adapt(model):
    """Freeze the base and add zero-initialized updates to Q and V."""
    from torch import nn

    class LoRA(nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.base = linear
            self.down = nn.Linear(linear.in_features, FIT["rank"], bias=False)
            self.up = nn.Linear(FIT["rank"], linear.out_features, bias=False)
            nn.init.zeros_(self.up.weight)
            self.to(linear.weight.device)

        def forward(self, inputs):
            update = self.up(self.down(inputs))
            return self.base(inputs) + update * (FIT["alpha"] / FIT["rank"])

    model.requires_grad_(False)
    layers = [
        (name, layer)
        for name, layer in model.named_modules()
        if name.rsplit(".", 1)[-1] in FIT["modules"]
    ]
    for projection in FIT["modules"]:
        if sum(name.split(".")[-1] == projection for name, _ in layers) != (
            model.config.num_hidden_layers
        ):
            raise ValueError("expected one projection of each kind per layer")
    for name, layer in layers:
        if not isinstance(layer, nn.Linear):
            raise ValueError("expected dense projections")
        parent, _, field = name.rpartition(".")
        setattr(model.get_submodule(parent), field, LoRA(layer))
    return {k: p for k, p in model.named_parameters() if p.requires_grad}


def restore(parameters, state):
    import torch

    if state.keys() != parameters.keys():
        raise ValueError("incomplete adapter")
    with torch.no_grad():
        for name, param in parameters.items():
            value = state[name]
            if value.shape != param.shape or value.dtype != param.dtype:
                raise ValueError("incompatible adapter")
            if not torch.isfinite(value).all():
                raise ValueError("nonfinite adapter")
            param.copy_(value)
