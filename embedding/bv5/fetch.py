"""Store the public sources of B-v5 with URL, date and SHA-256.

Live portals change every day. Only the fields named in `sources.py` are kept
of them, and only records under an open licence without contact details. The
snapshots are release files, so a second machine can verify them instead of
asking the portals again.
"""

import argparse
import gzip
import json
import shutil
import time
import tomllib
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from embedding.artifacts import private_directory, sha256, write_jsonl
from embedding.bv5 import documents, mkqa, sources, wikipedia

CONFIG = tomllib.loads(Path(__file__).with_name("bv5.toml").read_text())
# The build doesn't need the files of the attribution, about 2 GB.
PINNED = CONFIG["files"] | CONFIG["attribution"]["files"]


def download(url, path):
    request = urllib.request.Request(
        url, headers={"User-Agent": CONFIG["agent"]}
    )
    for wait in (10, 60, 0):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                with path.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
            break
        except OSError:
            if not wait:
                raise
            time.sleep(wait)
    path.chmod(0o600)


def pinned(root, name):
    """Return a pinned file; download it only if it is missing."""
    digest, url = PINNED[name]
    path = root / name
    if not path.exists():
        download(url, path)
    if sha256(path) != digest:
        raise ValueError(f"{name} has another hash")
    return path


def ckan_pages(source, raw):
    start = 0
    while True:
        path = raw / f"{start}.json"
        if not path.exists():
            download(source["urls"][0].format(start=start), path)
        found = json.loads(path.read_bytes())["result"]["results"]
        if not found:
            return
        yield path
        start += len(found)


def datacite_pages(source, raw):
    for client in source["clients"]:
        for page in range(source["pages"]):
            path = raw / f"{client}-{page}.json"
            if not path.exists():
                download(source["urls"][0].format(client=client), path)
            yield path


def csv_page(source, raw):
    path = raw / "export.csv"
    if not path.exists():
        download(source["urls"][0], path)
    yield path


PAGES = {
    "taiwan": csv_page,
    "egov": ckan_pages,
    "overheid": ckan_pages,
    "datacite": datacite_pages,
}


def compress(path):
    """Write gzip without name or time, so equal rows give equal bytes."""
    target = path.with_suffix(".jsonl.gz")
    with target.open("wb") as stream:
        with gzip.GzipFile("", "wb", 9, stream, mtime=0) as output:
            output.write(path.read_bytes())
    target.chmod(0o600)
    path.unlink()
    return target


def portal(root, name, source):
    raw = root / "raw" / name
    raw.mkdir(mode=0o700, parents=True, exist_ok=True)
    for path in PAGES[name](source, raw):
        for record in sources.ADAPTERS[name](path):
            text = f"{record['publisher']} {documents.full_text(record)}"
            is_open = sources.OPEN_LICENSE.search(record["license"])
            if is_open and not documents.personal(text):
                yield record


def snapshot(root, name):
    source = CONFIG["sources"][name]
    if name == "names":
        client = wikipedia.Client(CONFIG["agent"], root / "raw" / name)
        found = wikipedia.names(client, CONFIG["names"])
    elif name == "mkqa":
        titles = root / "raw" / "titles.gz"
        if not titles.exists():
            download(source["urls"][0], titles)
        found = mkqa.rows(
            pinned(root, "mkqa-all.jsonl.gz"),
            pinned(root, "nq.parquet"),
            titles,
        )
    else:
        found = portal(root, name, source)
    records = {record["id"]: record for record in found}
    rows = root / f"{name}.jsonl"
    write_jsonl(rows, [records[key] for key in sorted(records)])
    target = compress(rows)
    return {
        "source": name,
        "url": source["urls"][0],
        "license": source["license"],
        "fetched": datetime.now(timezone.utc).date().isoformat(),
        "records": len(records),
        "sha256": sha256(target),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    live = [name for name, row in CONFIG["sources"].items() if "live" in row]
    parser.add_argument("--live", choices=live, action="append", default=[])
    args = parser.parse_args()
    root = private_directory(args.root)
    for name in args.live:
        print(json.dumps(snapshot(root, name), ensure_ascii=False))
    if not args.live:
        for name in CONFIG["files"]:
            pinned(root, name)


if __name__ == "__main__":
    main()
