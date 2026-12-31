"""Download only the text part of the public checkpoint.

The checkpoint also has parts for pictures and sound, all in one large file.
The header of a safetensors file says where each tensor starts, so this
program asks the server for these bytes alone. It writes three files: the two
embedding tables, which no training changes, the layers, and the keys and
values that the last layers never use. The converter of llama.cpp needs the
third one to give every tensor the type that it has in the released file. An
index beside them lets other tools read the folder like any model. Run the
program again after a stop, and it goes on with the missing file.
"""

import argparse
import hashlib
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from reader.settings import BASE

SITE = "https://huggingface.co"
TEXT = "model.language_model."
TABLES = (TEXT + "embed_tokens.weight", TEXT + "embed_tokens_per_layer.weight")
FOLDER = (
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
)
PART = 1 << 26
CONNECTIONS = 4


def address(name):
    folder = (BASE["repository"], "resolve", BASE["revision"])
    return "/".join((SITE, *folder, name))


def read_bytes(name, start, size):
    """Read a range of a remote file, and refuse a short answer."""
    last = start + size - 1
    call = urllib.request.Request(
        address(name), headers={"Range": f"bytes={start}-{last}"}
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(call, timeout=120) as response:
                data = response.read()
            if response.status == 206 and len(data) == size:
                return data
        except OSError:
            if attempt == 4:
                raise
    raise OSError(f"the server didn't send the asked range of {name}")


def header(name):
    """Return the tensors of a remote file, and where their bytes begin."""
    size = int.from_bytes(read_bytes(name, 0, 8), "little")
    tensors = json.loads(read_bytes(name, 8, size))
    tensors.pop("__metadata__", None)
    return tensors, 8 + size


def packed(tensors):
    """Return the header of a file with these tensors, one after another."""
    place, table = 0, {}
    for name, item in tensors.items():
        size = item["data_offsets"][1] - item["data_offsets"][0]
        table[name] = {**item, "data_offsets": [place, place + size]}
        place += size
    text = json.dumps(table, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    return len(text).to_bytes(8, "little") + text


def ranges(tensors, begin):
    """Join neighbours, then cut the bytes into parts of one request."""
    joined = []
    for item in tensors.values():
        start, end = item["data_offsets"]
        if joined and joined[-1][1] == start:
            joined[-1][1] = end
        else:
            joined.append([start, end])
    return [
        (begin + at, min(PART, end - at))
        for start, end in joined
        for at in range(start, end, PART)
    ]


def fetch(name, tensors, begin, path):
    """Write the chosen tensors of a remote file, and return their hash."""
    part = path.with_suffix(".part")
    digest = hashlib.sha256()
    with part.open("wb") as out, ThreadPoolExecutor(CONNECTIONS) as pool:
        jobs = ranges(tensors, begin)
        out.write(first := packed(tensors))
        digest.update(first)
        # A few parts at a time, so that they don't pile up in memory.
        for at in range(0, len(jobs), CONNECTIONS):
            some = jobs[at : at + CONNECTIONS]
            for data in pool.map(lambda job: read_bytes(name, *job), some):
                out.write(data)
                digest.update(data)
    part.replace(path)
    return digest.hexdigest()


def write_index(folder, parts):
    """Say which file has which tensor, in the form of Transformers."""
    places = {
        name: f"{stem}.safetensors"
        for stem, tensors in parts.items()
        for name in tensors
    }
    index = {"metadata": {}, "weight_map": places}
    path = folder / "model.safetensors.index.json"
    path.write_text(json.dumps(index, indent=1), encoding="utf-8")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(mode=0o700, exist_ok=True)

    for name in FOLDER:
        with urllib.request.urlopen(address(name), timeout=120) as response:
            (args.folder / name).write_bytes(response.read())
    tensors, begin = header(BASE["file"])
    text = {k: v for k, v in tensors.items() if k.startswith(TEXT)}
    text = dict(sorted(text.items(), key=lambda item: item[1]["data_offsets"]))
    tables = {name: text.pop(name) for name in TABLES}
    unused, first = header(BASE["unused"])
    parts = {
        "model-tables": (BASE["file"], tables, begin),
        "model-layers": (BASE["file"], text, begin),
        "model-unused": (BASE["unused"], unused, first),
    }
    write_index(args.folder, {stem: part[1] for stem, part in parts.items()})
    for stem, (source, chosen, start) in parts.items():
        path = args.folder / f"{stem}.safetensors"
        if path.exists():
            continue
        found = fetch(source, chosen, start, path)
        print(json.dumps({"file": path.name, "sha256": found}), flush=True)


if __name__ == "__main__":
    main()
