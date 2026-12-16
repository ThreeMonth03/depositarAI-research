"""Merge the selected Ministral PEFT checkpoint and export a Q4_K_M GGUF."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from embedding.artifacts import private_directory, sha256
from scopeft.adapter import PROJECTIONS
from scopeft.export_adapter import LLAMA_CPP_REVISION
from scopeft.fit import BASE_REVISION

BASE_SHARDS = {
    "model-00001-of-00004.safetensors": (
        "95f4da19c81e6a06d4f0c61cac3dfdd85ef463a7955473dc4c07e570fd2342f9"
    ),
    "model-00002-of-00004.safetensors": (
        "18275e4c8413d0ed4b0cb8380fe1fd4faeee34189960fdd92ef5b0d3f4ed1b98"
    ),
    "model-00003-of-00004.safetensors": (
        "980d1d3635ae29a6e629e2f7ad589c882eba270c3f66da74da4f8ccb11845687"
    ),
    "model-00004-of-00004.safetensors": (
        "fa80e52af465c5644b18b623eeeebb1d50e47dafbee73816bf26f2473f88d369"
    ),
}
ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_SHA256 = (
    "462b0135c4a95699aa257e244152d6237a3631001c55e0057d4ae508e54c3797"
)
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_CONFIG_SHA256 = (
    "3ccb6ec660c76197d6f63b2892c4f813d10b74f3b58ed8a329c59702212f99be"
)
SNAPSHOT_METADATA = (
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)
RANK = 16


def adapter_targets():
    targets = {}
    for layer in range(34):
        for projection in PROJECTIONS:
            block = "self_attn" if projection in PROJECTIONS[:4] else "mlp"
            stem = f"model.layers.{layer}.{block}.{projection}"
            targets[f"language_model.{stem}.weight"] = tuple(
                f"base_model.model.{stem}.lora_{factor}.weight"
                for factor in ("A", "B")
            )
    return targets


def check_adapter(adapter):
    for name, expected in (
        (ADAPTER_CONFIG, ADAPTER_CONFIG_SHA256),
        (ADAPTER_WEIGHTS, ADAPTER_SHA256),
    ):
        if sha256(adapter / name) != expected:
            raise ValueError("expected the selected rank-16 PEFT checkpoint")
    config = json.loads((adapter / ADAPTER_CONFIG).read_bytes())
    return config["lora_alpha"] / config["r"]


def merge_projection(base, a, b, scale):
    import torch

    out_features, in_features = base.shape
    if a.shape != (RANK, in_features) or b.shape != (out_features, RANK):
        raise ValueError("LoRA factors do not match their base projection")
    result = torch.addmm(base.float(), b.float(), a.float(), alpha=scale)
    result = result.to(torch.float16)
    if not result.isfinite().all():
        raise ValueError("merged projection contains non-finite values")
    return result


def merge_shard(source, destination, adapter, targets, scale):
    from safetensors import safe_open
    from safetensors.torch import save_file

    with safe_open(source, framework="pt") as shard:
        weights = {key: shard.get_tensor(key) for key in shard.keys()}
        for key in targets.keys() & weights.keys():
            a, b = (adapter.get_tensor(name) for name in targets.pop(key))
            weights[key] = merge_projection(weights[key], a, b, scale)
        save_file(weights, destination, metadata=shard.metadata())


def merge(snapshot, adapter, destination):
    from safetensors import safe_open

    if (snapshot / "revision").read_text().strip() != BASE_REVISION:
        raise ValueError("expected the pinned BF16 base checkpoint")
    scale = check_adapter(adapter)
    targets = adapter_targets()
    destination.mkdir(mode=0o700)
    with safe_open(adapter / ADAPTER_WEIGHTS, framework="pt") as checkpoint:
        if set(checkpoint.keys()) != {
            name for factors in targets.values() for name in factors
        }:
            raise ValueError("incomplete or incompatible PEFT tensor set")
        for name, digest in BASE_SHARDS.items():
            if sha256(snapshot / name) != digest:
                raise ValueError("base weight shard digest mismatch")
            merge_shard(
                snapshot / name, destination / name, checkpoint, targets, scale
            )
    if targets:
        raise ValueError("base checkpoint is missing LoRA targets")
    for name in SNAPSHOT_METADATA:
        shutil.copyfile(snapshot / name, destination / name)


def verify_gguf(source, path):
    sys.path.insert(0, str(source / "gguf-py"))
    from gguf import GGUFReader, LlamaFileType

    model = GGUFReader(path)
    expected = {
        "general.architecture": "mistral3",
        "general.file_type": LlamaFileType.MOSTLY_Q4_K_M,
        "mistral3.block_count": 34,
    }
    for key, value in expected.items():
        if model.get_field(key).contents() != value:
            raise ValueError(f"unexpected merged GGUF metadata for {key}")
    names = {tensor.name for tensor in model.tensors}
    for layer in range(34):
        if f"blk.{layer}.attn_q.weight" not in names:
            raise ValueError("merged GGUF is missing a decoder block")


def convert(source, quantizer, snapshot, adapter, output):
    import torch

    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != LLAMA_CPP_REVISION:
        raise ValueError("use the pinned llama.cpp converter and quantizer")
    private_directory(output.parent)
    threads = len(os.sched_getaffinity(0))
    torch.set_num_threads(threads)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        work = Path(work)
        merged = work / "merged"
        full = work / "merged-f16.gguf"
        candidate = work / "candidate.gguf"
        merge(snapshot, adapter, merged)
        subprocess.run(
            [
                sys.executable,
                str(source / "convert_hf_to_gguf.py"),
                str(merged),
                "--outtype",
                "f16",
                "--outfile",
                str(full),
            ],
            check=True,
            stdout=sys.stderr,
        )
        subprocess.run(
            [quantizer, full, candidate, "Q4_K_M", str(threads)],
            check=True,
            stdout=sys.stderr,
        )
        verify_gguf(source, candidate)
        digest = sha256(candidate)
        os.link(candidate, output)
    return digest


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("llama_source", "quantizer", "snapshot", "adapter", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    digest = convert(
        args.llama_source.resolve(),
        args.quantizer.resolve(),
        args.snapshot,
        args.adapter,
        args.output.absolute(),
    )
    print(json.dumps({"gguf_sha256": digest}))


if __name__ == "__main__":
    main()
