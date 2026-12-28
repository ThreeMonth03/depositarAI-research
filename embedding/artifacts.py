"""Read and write the private Phase 1 artifacts."""

import gzip
import hashlib
import json
import os
import stat
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path

CONFIG = Path(__file__).with_name("arm_b.toml")


def settings():
    return tomllib.loads(CONFIG.read_text(encoding="utf-8"))


def private_directory(path):
    path = path.expanduser().absolute()
    if path.resolve() != path or path.stat().st_mode & 0o777 != 0o700:
        raise ValueError(f"{path} must be a non-symlink folder, mode 700")
    if any((folder / ".git").exists() for folder in (path, *path.parents)):
        raise ValueError("use a directory outside of a Git checkout")
    return path


def private_file(path):
    mode = path.lstat().st_mode
    if not stat.S_ISREG(mode) or mode & 0o777 != 0o600:
        raise ValueError(f"{path} must be a regular file with mode 600")
    return path


def jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def write_jsonl(path, rows):
    """Replace a private artifact only after it is complete."""
    fd, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=stream)
            stream.flush()
            os.fchmod(stream.fileno(), 0o600)
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def sync(path):
    """Put a file or a folder on the disk, and then its name in the parent."""
    for place in (path, path.parent):
        descriptor = os.open(place, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample_key(value):
    return hashlib.sha256(value.encode()).digest()


def product_window():
    now = datetime.now(timezone.utc)
    if now.hour == 20 and now.minute < 45:
        raise RuntimeError("product CPU maintenance window")
