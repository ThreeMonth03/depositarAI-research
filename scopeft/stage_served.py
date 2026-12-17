"""Stage a merged scope model with the live model's Ollama settings."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from embedding.artifacts import private_directory, sha256
from scopeft.stage_adapter import BASE_DIGEST, BASE_MANIFEST

PREFIX = "application/vnd.ollama.image."
BASE_MODEL = "ministral-3:8b-instruct-2512-q4_K_M"
CANDIDATE_MODEL = "ministral-3:ac8-r16-q4-k-m"


def digest_blob(store, entry):
    digest = entry["digest"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("invalid digest in the source Ollama manifest")
    path = store / "blobs" / digest.replace(":", "-", 1)
    if path.stat().st_size != entry["size"] or sha256(path) != digest[7:]:
        raise ValueError("live Ollama layer differs from the manifest")
    return path


def data_entry(entry, data):
    return {
        **entry,
        "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
        "size": len(data),
    }


def modelfile(name, config, layers, num_ctx):
    def quoted(value):
        if '"""' in value:
            raise ValueError("unexpected triple quote in a live setting")
        return f'"""{value}"""'

    lines = [f"FROM ./{name}"]
    for field in ("template", "system", "license"):
        if field in layers:
            value = layers[field].read_bytes().decode()
            lines.append(f"{field.upper()} {quoted(value)}")
    for field in ("renderer", "parser", "requires"):
        if config.get(field):
            lines.append(f"{field.upper()} {quoted(config[field])}")
    parameters = json.loads(layers["params"].read_bytes())
    if parameters.get("num_ctx", num_ctx) != num_ctx:
        raise ValueError("capture the live context length")
    for key, values in sorted({**parameters, "num_ctx": num_ctx}.items()):
        for value in values if isinstance(values, list) else [values]:
            literal = (
                quoted(value) if isinstance(value, str) else json.dumps(value)
            )
            lines.append(f"PARAMETER {key} {literal}")
    return "\n".join(lines) + "\n"


def write_once(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent) as output:
        output.write(data)
        output.flush()
        try:
            os.link(output.name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(
                    "staged path already contains another artifact"
                ) from None


def stage(store, candidate, num_ctx):
    private_directory(store)
    private_directory(candidate.parent)
    base = store / BASE_MANIFEST
    if sha256(base) != BASE_DIGEST:
        raise ValueError("expected the live AC-3 base manifest snapshot")
    manifest = json.loads(base.read_bytes())
    entries = {entry["mediaType"]: entry for entry in manifest["layers"]}
    paths = {
        key.removeprefix(PREFIX): digest_blob(store, entry)
        for key, entry in entries.items()
    }
    config = json.loads(digest_blob(store, manifest["config"]).read_bytes())
    template = modelfile(candidate.name, config, paths, num_ctx)
    model_digest = "sha256:" + sha256(candidate)
    model_blob = store / "blobs" / model_digest.replace(":", "-", 1)
    with candidate.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError("expected a standalone merged GGUF")
    if not model_blob.exists():
        os.link(candidate, model_blob)
    if not os.path.samefile(candidate, model_blob):
        raise ValueError("candidate blob already points to a different file")
    entries[PREFIX + "model"].update(
        digest=model_digest, size=candidate.stat().st_size
    )
    # The live manifest counts its embedded vision tensors. The scope
    # candidate serves the merged text model and reports its own GGUF metadata.
    config.pop("model_type", None)
    config["rootfs"]["diff_ids"] = [
        entry["digest"] for entry in manifest["layers"]
    ]
    config_bytes = json.dumps(config, separators=(",", ":")).encode()
    manifest["config"] = data_entry(manifest["config"], config_bytes)
    config_blob = manifest["config"]["digest"].replace(":", "-", 1)
    write_once(store / "blobs" / config_blob, config_bytes)
    candidate_manifest = json.dumps(manifest, separators=(",", ":")).encode()
    path = candidate.with_name("Modelfile")
    write_once(path, template.encode())
    write_once(
        base.with_name(CANDIDATE_MODEL.split(":")[1]), candidate_manifest
    )
    return {
        "base": {
            "name": BASE_MODEL,
            "digest": BASE_DIGEST,
            "gguf_sha256": paths["model"].name.removeprefix("sha256-"),
        },
        "candidate": {
            "name": CANDIDATE_MODEL,
            "digest": hashlib.sha256(candidate_manifest).hexdigest(),
            "gguf_sha256": model_digest[7:],
            "modelfile_sha256": sha256(path),
        },
        "num_ctx": num_ctx,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--num-ctx", type=int, required=True)
    args = parser.parse_args()
    print(
        json.dumps(stage(args.store, args.candidate.absolute(), args.num_ctx))
    )


if __name__ == "__main__":
    main()
