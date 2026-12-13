"""Load pinned FP32 rerankers and form product-compatible pair inputs."""

import hashlib
import math
import sys
import tomllib
from pathlib import Path

from embedding.artifacts import sha256

CONFIG = Path(__file__).with_name("rr13.toml")
SETTINGS = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
RECIPE = SETTINGS["experiment"]
PROMPT = "question:{query} \n \n passage:{passage}"
CAP = RECIPE["max_candidates"]


def file_hashes(arm):
    return {item["name"]: item["digest"] for item in SETTINGS[arm]["files"]}


TEACHER_HASH = file_hashes("teacher")["model.safetensors"]


def use_standard_ops(threads=4):
    """Use installed torch operators, including on an older Pascal GPU."""
    sys.modules["kernels"] = None
    import torch

    if torch.__version__.startswith("2.14."):
        from torch._native.registry import deregister_op_overrides

        deregister_op_overrides(disable_dispatch_keys=("CPU", "CUDA"))
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def require_pascal():
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected one visible research GPU")
    props = torch.cuda.get_device_properties(0)
    if (
        torch.cuda.get_device_capability() != (6, 1)
        or "1080 Ti" not in props.name
    ):
        raise RuntimeError("expected the research GTX 1080 Ti")


def verify_model(path, arm):
    expected = file_hashes(arm)
    names = {entry.name for entry in path.iterdir()}
    if arm == "teacher":
        names.discard("BASE.SHA256")
    if names != expected.keys():
        raise ValueError("unexpected files in model snapshot")
    for name, digest in expected.items():
        if sha256(path / name) != digest:
            raise ValueError("model snapshot digest mismatch")


def load_pinned(path, arm):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    verify_model(path, arm)
    teacher = arm == "teacher"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        num_labels=1,
        local_files_only=True,
        trust_remote_code=teacher,
        torch_dtype=torch.float32,
        attn_implementation="eager" if teacher else "sdpa",
        use_safetensors=teacher,
        weights_only=True,
        **({} if teacher else {"reference_compile": False}),
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    if teacher:
        model.config.use_cache = False
    return tokenizer, model


def encode(tokenizer, pairs, teacher, max_tokens):
    queries, passages = zip(*pairs, strict=True)
    opts = {"truncation": True, "max_length": max_tokens}
    if teacher:
        return tokenizer(
            [PROMPT.format(query=q, passage=p) for q, p in pairs], **opts
        )
    return tokenizer(list(queries), list(passages), **opts)


def as_rows(encoding):
    keys = tuple(encoding)
    return [
        dict(zip(keys, row, strict=True))
        for row in zip(*(encoding[key] for key in keys), strict=True)
    ]


def batch_logits(model, tokenizer, rows, teacher, device):
    options = {"use_cache": False} if teacher else {}
    batch = tokenizer.pad(rows, padding=True, return_tensors="pt").to(device)
    return model(**batch, **options).logits.reshape(-1).float()


def score_call(model, tokenizer, pairs, teacher, device):
    import torch

    if not 1 <= len(pairs) <= CAP:
        raise ValueError("candidate call size exceeds the product cap")
    with torch.inference_mode():
        encoded = as_rows(
            encode(tokenizer, pairs, teacher, RECIPE["max_tokens"])
        )
        scores = batch_logits(
            model, tokenizer, encoded, teacher, device
        ).tolist()
    if len(scores) != len(pairs) or not all(map(math.isfinite, scores)):
        raise ValueError("invalid ranker scores")
    return scores


def load_checkpoint(checkpoint, metadata, arm, expected):
    import torch
    from safetensors.torch import load, load_file
    from transformers import (
        AutoConfig,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    for name, digest in file_hashes(arm).items():
        if name != "pytorch_model.bin" and sha256(metadata / name) != digest:
            raise ValueError("student metadata digest mismatch")
    streamed = isinstance(checkpoint, bytes)
    digest = (
        hashlib.sha256(checkpoint).hexdigest()
        if streamed
        else sha256(checkpoint)
    )
    if digest != expected:
        raise ValueError("student checkpoint digest mismatch")
    tokenizer = AutoTokenizer.from_pretrained(metadata, local_files_only=True)
    config = AutoConfig.from_pretrained(
        metadata, num_labels=1, local_files_only=True, reference_compile=False
    )
    model = AutoModelForSequenceClassification.from_config(
        config, torch_dtype=torch.float32, attn_implementation="sdpa"
    )
    model.load_state_dict(
        load(checkpoint) if streamed else load_file(checkpoint)
    )
    return tokenizer, model.eval()
