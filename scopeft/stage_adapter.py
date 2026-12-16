"""Stage a GGUF LoRA layer next to an unchanged AC-3 model manifest."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from embedding.artifacts import sha256

BASE_MANIFEST = (
    "manifests/registry.ollama.ai/library/ministral-3/8b-instruct-2512-q4_K_M"
)
BASE_DIGEST = (
    "1922accd5827ebe6829e536369195db25eaf664528dc66206d646ea3bb386b71"
)
ADAPTER_MEDIA = "application/vnd.ollama.image.adapter"


def adapter_manifest(base, adapter_digest, size):
    """Add one layer while preserving the base model, template and options."""
    if hashlib.sha256(base).hexdigest() != BASE_DIGEST:
        raise ValueError("use the unchanged AC-3 Ministral manifest")
    manifest = json.loads(base)
    manifest["layers"].append(
        {
            "mediaType": ADAPTER_MEDIA,
            "digest": f"sha256:{adapter_digest}",
            "size": size,
        }
    )
    return json.dumps(manifest, separators=(",", ":")).encode()


def stage(store, adapter, tag):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", tag):
        raise ValueError("choose a local alphanumeric Ollama tag")
    with adapter.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError("expected a GGUF adapter")
    digest = sha256(adapter)
    base = store / BASE_MANIFEST
    data = adapter_manifest(base.read_bytes(), digest, adapter.stat().st_size)
    blob = store / "blobs" / f"sha256-{digest}"
    if not blob.exists():
        with adapter.open("rb") as source, blob.open("xb") as target:
            shutil.copyfileobj(source, target)
    if sha256(blob) != digest:
        raise ValueError("staged adapter changed while copying")
    manifest = base.with_name(tag)
    if not manifest.exists():
        with manifest.open("xb") as stream:
            stream.write(data)
    if manifest.read_bytes() != data:
        raise ValueError("local Ollama tag already names another artifact")
    return {
        "model": f"ministral-3:{tag}",
        "model_digest": hashlib.sha256(data).hexdigest(),
        "adapter_digest": digest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("tag")
    args = parser.parse_args()
    print(
        json.dumps(stage(args.store, args.adapter, args.tag), sort_keys=True)
    )


if __name__ == "__main__":
    main()
