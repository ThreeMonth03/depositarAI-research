"""Scan reachable history with the default Gitleaks rules."""

import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile


MANIFEST = ".github/security/gitleaks-reviewed.json"
FINGERPRINT = re.compile(
    r"([0-9a-f]{40}):([^:\x00\r\n]+):generic-api-key:([1-9][0-9]{0,7})"
)
REVIEW_REASONS = {
    "public_artifact_digest",
    "public_source_revision",
    "nonsecret_argument_identifier",
}


def git(*args):
    return subprocess.check_output(
        ["git", *args], stderr=subprocess.DEVNULL, timeout=30
    )


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate manifest key")
    return result


def reviewed_position(item):
    if (
        type(item) is not dict
        or set(item) != {"fingerprint", "reasonCode"}
        or item["reasonCode"] not in REVIEW_REASONS
    ):
        raise ValueError("invalid review entry")
    fingerprint = item["fingerprint"]
    match = FINGERPRINT.fullmatch(fingerprint)
    if match is None:
        raise ValueError("invalid review fingerprint")
    commit, path, line = match.groups()
    relative = PurePosixPath(path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("invalid review path")
    git("merge-base", "--is-ancestor", commit, "HEAD")
    if int(line) > len(git("show", f"{commit}:{path}").splitlines()):
        raise ValueError("invalid review line")
    return fingerprint


def reviewed_fingerprints():
    raw = git("show", f"HEAD:{MANIFEST}")
    if len(raw) > 64 * 1024:
        raise ValueError("review manifest too large")
    manifest = json.loads(raw, object_pairs_hook=unique_object)
    if (
        type(manifest) is not dict
        or set(manifest) != {"schema_version", "entries"}
        or type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
        or type(manifest["entries"]) is not list
        or len(manifest["entries"]) > 256
    ):
        raise ValueError("invalid review manifest")
    fingerprints = [reviewed_position(item) for item in manifest["entries"]]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("duplicate review fingerprint")
    return fingerprints


def scan(scanner, directory, fingerprints):
    config = directory / "default.toml"
    config.write_text("[extend]\nuseDefault = true\n", encoding="ascii")
    ignore = directory / "reviewed.gitleaksignore"
    ignore.write_text("".join(f"{value}\n" for value in fingerprints))
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("GITLEAKS_")
    }
    subprocess.run(
        [
            scanner,
            "git",
            "--config",
            config,
            "--gitleaks-ignore-path",
            ignore,
            "--ignore-gitleaks-allow",
            "--redact=100",
            "--no-banner",
            "--log-level",
            "error",
            "--timeout",
            "300",
            "--log-opts=HEAD",
            ".",
        ],
        check=True,
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=330,
    )


def main(scanner):
    try:
        fingerprints = reviewed_fingerprints()
        with tempfile.TemporaryDirectory(prefix="research-secrets-") as work:
            scan(scanner, Path(work), fingerprints)
    except (OSError, TypeError, ValueError, subprocess.SubprocessError):
        print("Gitleaks history scan failed.", file=sys.stderr)
        return 1
    print("Gitleaks history scan passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
