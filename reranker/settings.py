"""Read the settings of the model and its training, and name the code."""

import hashlib
import tomllib
from pathlib import Path

HERE = Path(__file__).parent
SPEC = tomllib.loads((HERE / "trial.toml").read_text(encoding="utf-8"))
MODEL = SPEC["model"]
PRODUCT = SPEC["product"]
FIT = SPEC["fit"]
RECIPES = SPEC["recipes"]


def identity():
    """Bind a run to all code, settings and prompts that it could use."""
    digest = hashlib.sha256()
    for folder in ("embedding", "reranker"):
        for path in sorted((HERE.parent / folder).rglob("*")):
            if path.suffix in {".py", ".toml", ".txt"}:
                name = str(path.relative_to(HERE.parent))
                digest.update(f"{name}\0".encode())
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"code_sha256": digest.hexdigest()}
