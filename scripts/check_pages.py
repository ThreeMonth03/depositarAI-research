"""Follow the pages of both published models as a stranger, and compare.

Start it after an upload, with Python 3.12, llama-server and 20 GB of free
disk. Ollama is tried too if it is installed. No account is used:

    python scripts/check_pages.py NEW_FOLDER [LOCAL_PAGES]

The commands, the code and the results come from the pages. A block of text
there is what the code before it has to print. The page also says how far a
number may be off, and has the SHA-256 of the weights. Before an upload,
LOCAL_PAGES is a folder with one folder for each page. Then a copy takes the
place of `hf download`, and nobody asks for the links to our repositories.
"""

import hashlib
import os
import re
import shutil
import subprocess
import sys
import venv
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

OWNER = "threemonth03"
PAGES = (
    "depositarai-request-filter-ministral-3-8b",
    "Llama-depositarai-dataset-search-embeddinggemma-2",
)
BLOCK = re.compile(r"^```(sh|python|text)\n(.*?)^```$", re.M | re.S)
WEIGHTS = re.compile(r"`([\w.-]+\.(?:gguf|safetensors))`.*`([0-9a-f]{64})`")
LINK = re.compile(r"https://github\.com/ThreeMonth03/[^\s)#]+")
ADDRESS = "https://huggingface.co/threemonth03/NAME/raw/main/README.md"
WAIT = (
    "curl -sf --retry 900 --retry-delay 1 --retry-all-errors -o /dev/null "
    "http://localhost:PORT/health"
)


def agree(printed, expected, tolerance):
    """Compare the words exactly, and the numbers with a tolerance."""
    texts = (printed.strip(), expected.strip())
    one, other = (re.split(r"(\d+\.\d+)", text) for text in texts)
    return one[::2] == other[::2] and all(
        abs(float(a) - float(b)) <= tolerance
        for a, b in zip(one[1::2], other[1::2], strict=True)
    )


def follow(page, folder, env):
    """Run the blocks of a page, and yield whether each result is right."""

    def run(*command):
        done = subprocess.run(
            command, cwd=folder, env=env, check=True, stdout=subprocess.PIPE
        )
        return done.stdout.decode()

    limit = re.search(r"by up to (\d\.\d+)", page)
    tolerance = float(limit[1]) if limit else 0
    code = printed = expected = ""
    servers = []
    try:
        for kind, block in BLOCK.findall(page):
            if kind == "text":
                expected = block
                yield agree(printed, expected, tolerance), printed
            elif kind == "python":
                code, printed = block, run("python", "-c", block)
            elif block.startswith("llama-server"):
                port = re.findall(r"--port (\d+)", block)[0]
                servers.append(
                    subprocess.Popen(
                        ["bash", "-c", f"exec {block}"], cwd=folder, env=env
                    )
                )
                run(*WAIT.replace("PORT", port).split())
            elif not block.startswith("ollama"):
                run("bash", "-euc", block)
            elif shutil.which("ollama"):
                run("bash", "-euc", block)
                printed = run("python", "-c", code.replace("8080", "11434"))
                yield agree(printed, expected, tolerance), "Ollama: " + printed
            else:
                yield False, "not tried, because Ollama isn't installed"
    finally:
        for server in servers:
            server.terminate()
            server.wait()
    for name, expected in WEIGHTS.findall(page):
        with next(folder.parent.rglob(name)).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        yield digest == expected, f"{name} {digest}"


def answers(address):
    """Say whether a page has this address."""
    try:
        with urlopen(address, timeout=60):
            return True
    except URLError:
        return False


def attempt(page, folder, env):
    """Follow a page, and count a command that fails as a wrong result."""
    try:
        yield from follow(page, folder, env)
    except subprocess.CalledProcessError as error:
        yield False, f"This failed: {' '.join(error.cmd)}"


def main():
    root, *local = (Path(name).absolute() for name in sys.argv[1:])
    root.mkdir()
    venv.create(root / "venv", with_pip=True)
    # Without the user's settings, no program finds an account.
    env = {name: os.environ[name] for name in os.environ if "HF_" not in name}
    env["PATH"] = f"{root / 'venv' / 'bin'}:{env['PATH']}"
    env["HF_HOME"] = str(root / "hf")
    wrong = 0
    for name in PAGES:
        folder = root / name
        folder.mkdir()
        address = ADDRESS.replace("NAME", name)
        if local:
            address = (local[0] / name / "README.md").as_uri()
        with urlopen(address, timeout=60) as response:
            page = response.read().decode()
        if local:  # Then every program finds the files in its own folder.
            files = f"{OWNER}/{name}"
            shutil.copytree(local[0] / name, folder / files, symlinks=True)
            download = rf"hf download {files}.*?--local-dir"
            page = re.sub(f"(?s){download}", f"cp -r {files}", page)
        else:
            missing = [x for x in set(LINK.findall(page)) if not answers(x)]
            wrong += len(missing)
            for address in missing:
                print("WRONG", name, "no page:", address, flush=True)
        for good, what in attempt(page, folder, env):
            wrong += not good
            print("right" if good else "WRONG", name, what.strip(), flush=True)
    sys.exit(min(wrong, 1))


if __name__ == "__main__":
    main()
