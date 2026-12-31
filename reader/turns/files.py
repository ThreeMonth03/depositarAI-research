"""Write the files of a run, and tell which text a verdict belongs to."""

import hashlib
import json
import re

from reader.turns.settings import TURNS

ADDRESS = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")  # of a person


def save(path, found):
    """Write all rows at once, so that a file is whole or absent."""
    part = path.with_suffix(".part")
    with part.open("w", encoding="utf-8") as stream:
        for row in found:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    part.replace(path)


def report(folder, name, counts):
    """Print what a step counted, and keep it for the data card."""
    text = json.dumps(counts, ensure_ascii=False, indent=1, sort_keys=True)
    (folder / f"counts-{name}.json").write_text(text + "\n", encoding="utf-8")
    print(name, text, flush=True)


def identity(plan, message=None):
    """Name a plan, or a turn, at one version of the site's code."""
    held = [plan, message, TURNS["product"]["commit"]]
    text = json.dumps(held, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def mark(message):
    """Name a message without showing it."""
    return hashlib.sha256(message.encode()).hexdigest()


def digest(path):
    """Return the SHA-256 of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
