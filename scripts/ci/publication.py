"""Check committed trees for research data and private infrastructure."""

import re
import subprocess
import sys


MAX_BYTES = 1024**2
DATA_SUFFIXES = (
    b".arrow",
    b".bin",
    b".csv",
    b".gguf",
    b".jsonl",
    b".ndjson",
    b".npy",
    b".npz",
    b".onnx",
    b".parquet",
    b".pt",
    b".pth",
    b".qrels",
    b".safetensors",
    b".sqlite",
    b".tsv",
)
DATA_HEADERS = (b"\x93NUMPY", b"GGUF", b"PAR1", b"ARROW1", b"SQLite format 3")
DATA_PATHS = {b"artifacts", b"data", b"mlruns", b"models", b"runs"}
ARCHIVE_SUFFIXES = (
    b".7z",
    b".ar",
    b".bz",
    b".bz2",
    b".cab",
    b".cpio",
    b".gz",
    b".lz",
    b".lz4",
    b".lzma",
    b".rar",
    b".tar",
    b".taz",
    b".tbz",
    b".tbz2",
    b".tgz",
    b".tlz",
    b".txz",
    b".whl",
    b".xz",
    b".z",
    b".zip",
    b".zst",
)
ARCHIVE_HEADERS = (
    b"7z\xbc\xaf\x27\x1c",
    b"!<arch>\n",
    b"BZh",
    b"MSCF",
    b"070701",
    b"070702",
    b"070707",
    b"\x1f\x8b",
    b"LZIP",
    b"\x04\x22\x4d\x18",
    b"Rar!\x1a\x07",
    b"\xfd7zXZ\x00",
    b"\x1f\x9d",
    b"PK\x03\x04",
    b"PK\x05\x06",
    b"PK\x07\x08",
    b"\x28\xb5\x2f\xfd",
)
# Any path segment named "home" or ending in "_home".
HOME_PATH = re.compile(
    rb"(?i)/(?:Users|root|(?:[a-z0-9]+_)*home)/|[a-z]:[\\/]Users[\\/]"
)
PRIVATE_HOST = re.compile(
    rb"(?i)\b(?:[a-z0-9][a-z0-9-]*\.)+(?:corp|internal|lan|local)(?![\w.-])"
)
SSH_HOST = re.compile(
    rb"(?im)(?:^\s*hostname\s+|ssh://(?:[a-z0-9_-]+@)?)([a-z0-9-]+)"
    rb"(?=[:/\s\x22']|$)"
)
OCTET = rb"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
PRIVATE_IPV4 = re.compile(
    rb"(?<![0-9])(?<![0-9]\.)"
    rb"(?:10\." + OCTET + rb"|172\.(?:1[6-9]|2[0-9]|3[01])|192\.168)"
    rb"\." + OCTET + rb"\." + OCTET + rb"(?![0-9]|\.[0-9])"
)


def private_details(value):
    if HOME_PATH.search(value):
        return "absolute home path"
    if PRIVATE_IPV4.search(value):
        return "private IPv4 address"
    if PRIVATE_HOST.search(value) or SSH_HOST.search(value):
        return "private hostname"
    return None


def path_violation(path, size):
    if size > MAX_BYTES:
        return "file over 1 MiB"
    if path.lower().endswith(DATA_SUFFIXES + ARCHIVE_SUFFIXES):
        return "data or archive suffix"
    if DATA_PATHS.intersection(path.lower().split(b"/")[:-1]):
        return "research artifact directory"
    return private_details(path)


def content_violation(payload):
    if payload.startswith(ARCHIVE_HEADERS) or payload[257:262] == b"ustar":
        return "archive signature"
    if b"\0" in payload or payload.startswith(DATA_HEADERS):
        return "binary or data signature"
    if payload.lstrip().startswith((b"{", b"[")):
        if all(key in payload for key in (b'"cases"', b'"turns"', b'"query"')):
            return "evaluation data signature"
        if all(
            key in payload
            for key in (b'"query"', b'"document"', b'"negatives"')
        ):
            return "training data signature"
    return private_details(payload)


def git(*args):
    return subprocess.check_output(
        ["git", *args], stderr=subprocess.DEVNULL, timeout=30
    )


def scan(revision, base):
    # Include the final tree even when the base and head are identical.
    commits = git("rev-list", revision, *([f"^{base}"] if base else []))
    revisions = dict.fromkeys([revision.encode(), *commits.splitlines()])
    checked = {}
    failures = set()
    for commit in revisions:
        entries = git("ls-tree", "-r", "-z", "--long", commit.decode())
        for entry in entries.split(b"\0")[:-1]:
            metadata, path = entry.split(b"\t", 1)
            _, kind, object_id, size = metadata.split()
            reason = path_violation(path, int(size) if kind == b"blob" else 0)
            if reason is None and kind == b"blob":
                if object_id not in checked:
                    payload = git("cat-file", "blob", object_id.decode())
                    checked[object_id] = content_violation(payload)
                reason = checked[object_id]
            if reason:
                failures.add((reason, object_id.decode()))
    return failures


def main():
    revision = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
    base = sys.argv[2] if len(sys.argv) > 2 else ""
    try:
        head = git("rev-parse", "--verify", "--end-of-options", revision)
        base = (
            git("rev-parse", "--verify", "--end-of-options", base)
            .decode()
            .strip()
            if base and base.strip("0")
            else ""
        )
        failures = scan(head.decode().strip(), base)
    except (OSError, ValueError, subprocess.SubprocessError):
        print("Could not verify committed trees.", file=sys.stderr)
        return 2
    for reason, object_id in sorted(failures):
        print(f"{reason} (Git object {object_id[:12]})", file=sys.stderr)
    if failures:
        return 1
    print("Publication guard passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
