"""Let the training machine run the listed fits by itself, one after another.

The search starts a fit only when it has collected the one before, so a lost
connection would leave the card idle. The queue gives each fit the folder, the
settings and the start command that the search would use. The search then finds
the fit there, waits for it and collects it as its own.

    python -m embedding.fit_queue begin SITE.toml LIST.toml
    python -m embedding.fit_queue times SITE.toml LIST.toml

SITE.toml is the file of embedding.search. "times" prints who started each fit,
its real times, and when it was collected. The queue deletes nothing.
"""

import argparse
import csv
import hashlib
import io
import sys
import tarfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from embedding import search
from embedding.artifacts import sha256

SCRIPT = search.REPO / "scripts" / "fit-queue.sh"
# The search and the queue must make the same folders, settings and commands.
SAME = ("embedding/search.py", "embedding/round2.toml")
COLUMNS = (
    *("run", "attempt", "started_by", "row_written"),
    *("began", "ended", "exit_code", "collected"),
)


class Queue(search.Lab):
    """Prepare fits as the search does, but keep their start commands."""

    def __init__(self, spec, site, file):
        # It refuses changed files, so the list is in a commit.
        super().__init__(spec, site)
        self.list = tomllib.loads(file.read_text(encoding="utf-8"))
        self.commit = self.list["commit"]
        self.queue = self.gpu_folder / f"queue-{sha256(file)[:12]}"
        self.command = None
        self.starting = False

    def runs(self):
        """Yield each listed fit with its folder and its settings file."""
        stage, seed, data, stop = (
            self.list[key] for key in ("stage", "seed", "data", "stop_epoch")
        )
        for name in self.list["recipes"]:
            settings = {**self.spec["fixed"], **self.spec["recipes"][name]}
            run = search.Run(stage, name, seed, data, stop, settings)
            row = {"run": run.key, "attempt": "1", "commit": self.commit}
            yield run, row, search.recipe(self.spec, run).encode()

    def remote(self, command, **options):
        if self.starting:
            self.command = command
            return None
        return super().remote(command, **options)

    def launch(self, row, script, *args):
        self.starting = True
        super().launch(row, script, *args)
        self.starting = False
        name = f"{search.folder_name(row)}.sh"
        self.send(f"{self.command}\n".encode(), self.queue / name)

    def files(self):
        """Return the registered digest of each file that a fit reads."""
        code = search.git("archive", self.commit, "embedding", "scripts")
        found = {}
        with tarfile.open(fileobj=io.BytesIO(code)) as archive:
            for member in archive:
                if part := archive.extractfile(member):
                    name = f"code-{self.commit}/{member.name}"
                    found[name] = hashlib.sha256(part.read()).hexdigest()
        spec, data = self.spec, self.list["data"]
        base = PurePosixPath(self.site["base"])
        weights = spec["baselines"]["base"]["sha256"]
        words = spec["export"]["vocabulary_sha256"]
        return found | {
            f"{data}.jsonl": spec["data"][data]["sha256"],
            "documents.json": spec["sets"]["documents_sha256"],
            str(base / "model.safetensors"): weights,
            str(base / "tokenizer.json"): words,
        }

    def begin(self):
        """Send all fits, then start the queue on the training machine."""
        for name in SAME:
            old = search.git("show", f"{self.commit}:{name}")
            if old != (search.REPO / name).read_bytes():
                raise search.Stop(f"{name} isn't that of the search")
        files = self.files()
        fits = []
        self.remote(f"umask 077; mkdir -p {search.quote(self.queue)}")
        for run, row, settings in self.runs():
            fit = search.folder_name(row)
            made = hashlib.sha256(settings).hexdigest()
            if made != self.list["recipes"][run.name]:
                raise search.Stop(f"{run.key} has other settings")
            files[str(PurePosixPath(fit, "recipe.toml"))] = made
            fits.append(fit)
            self.start(run, row, self.gpu_folder / fit)
        lines = [f"{value}  {name}\n" for name, value in files.items()]
        self.send("".join(lines).encode(), self.queue / "files.sha256")
        self.send("\n".join([*fits, ""]).encode(), self.queue / "fits.txt")
        self.send(SCRIPT.read_bytes(), self.queue / SCRIPT.name)
        folder, name = search.quote(self.gpu_folder), self.queue.name
        self.remote(
            f"cd {folder} && {{ setsid nohup bash {name}/{SCRIPT.name} {name}"
            " > /dev/null 2>&1 < /dev/null & }"
        )

    def times(self):
        """Print the times that the training machine wrote."""
        log = self.fetch(self.queue / "log", self.folder / self.queue.name)
        lines = log.read_text(encoding="utf-8").splitlines()
        queued = {line.split()[-1] for line in lines if " started " in line}
        writer = csv.DictWriter(sys.stdout, COLUMNS, lineterminator="\n")
        writer.writeheader()
        for run, row, _ in self.runs():
            fit = search.folder_name(row)
            state = self.state(self.gpu_folder / fit)
            began, code, ended = state if len(state) == 3 else [None] * 3
            copy = self.folder / fit / "training-run.jsonl"
            made = copy.stat().st_mtime if copy.exists() else None
            writer.writerow(
                {
                    "run": run.key,
                    "attempt": row["attempt"],
                    "started_by": "queue" if fit in queued else "search",
                    "row_written": "after" if fit in queued else "before",
                    "began": clock(began),
                    "ended": clock(ended),
                    "exit_code": code,
                    "collected": clock(made),
                }
            )


def clock(seconds):
    if seconds is None:
        return ""
    return datetime.fromtimestamp(int(seconds), UTC).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("begin", "times"))
    parser.add_argument("site", type=Path)
    parser.add_argument("list", type=Path)
    args = parser.parse_args()
    spec, site = (
        tomllib.loads(file.read_text(encoding="utf-8"))
        for file in (search.SPEC, args.site)
    )
    try:
        getattr(Queue(spec, site, args.list), args.command)()
    except search.Stop as error:
        raise SystemExit(f"stopped: {error}") from None


if __name__ == "__main__":
    main()
