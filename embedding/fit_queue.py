"""Let the training machine run the listed fits by itself, one after another.

The search starts a fit only when it has collected the one before, so a lost
connection would leave the card idle. The queue gives each fit the folder, the
settings and the command that the search would use. For the search, the listed
fits are running from then on: it waits for each of them and collects it.

    python -m embedding.fit_queue begin SITE.toml LIST.toml
    python -m embedding.fit_queue times SITE.toml LIST.toml

SITE.toml is the file of embedding.search. "times" prints who started each fit,
its real times, and when it was collected. The queue deletes nothing. After a
restart of the machine, "begin" goes on with the fits that haven't started.
"""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from embedding import search
from embedding.artifacts import sha256

SCRIPT = search.REPO / "scripts" / "run_queue.py"
# The search and the queue must make the same folders, settings and commands.
SAME = ("embedding/search.py", "embedding/round2.toml")
# "row_written" tells if the table of runs got its row before the start.
COLUMNS = (
    *("run", "attempt", "started_by", "row_written"),
    *("began", "ended", "exit_code", "collected"),
)


class Queue(search.Lab):
    """Prepare the listed fits as the search does."""

    def __init__(self, spec, site, file):
        # It refuses changed files, so the list is in a commit.
        super().__init__(spec, site)
        self.list = tomllib.loads(file.read_text(encoding="utf-8"))
        # The commit of the search, not of this program.
        self.commit = self.list["commit"]
        self.queue = self.gpu_folder / f"queue-{sha256(file)[:12]}"

    def runs(self):
        """Yield each listed fit with its folder."""
        stage, seed, data, stop = (
            self.list[key] for key in ("stage", "seed", "data", "stop_epoch")
        )
        for name in self.list["recipes"]:
            settings = {**self.spec["fixed"], **self.spec["recipes"][name]}
            run = search.Run(stage, name, seed, data, stop, settings)
            row = {"run": run.key, "attempt": "1", "commit": self.commit}
            yield run, search.folder_name(row)

    def files(self, data):
        """Return the registered digest of each file that all fits read."""
        code = search.git("archive", self.commit, "embedding", "scripts")
        found = {}
        with tarfile.open(fileobj=io.BytesIO(code)) as archive:
            for member in archive:
                if part := archive.extractfile(member):
                    name = f"code-{self.commit}/{member.name}"
                    found[name] = hashlib.sha256(part.read()).hexdigest()
        spec, base = self.spec, PurePosixPath(self.site["base"])
        more = {
            self.queue / data: spec["data"][self.list["data"]],
            base / "model.safetensors": spec["baselines"]["base"],
        }
        found |= {str(name): part["sha256"] for name, part in more.items()}
        texts, words = self.queue / "documents.json", base / "tokenizer.json"
        found[str(texts)] = spec["sets"]["documents_sha256"]
        found[str(words)] = spec["export"]["vocabulary_sha256"]
        return found

    def seconds(self, runs):
        """Return the expected times, and what is left of the budget."""
        others = [row for row in self.rows() if row["stage"] != "0"]
        if {row["commit"] for row in others} - {self.commit}:
            raise search.Stop("the search uses another commit")
        budget = self.spec["budget"]
        left = budget["hours"] - budget["reserve"]
        left -= sum(float(row["hours"]) for row in self.rows())
        times = [search.expected_hours(self.spec, run) for run in runs]
        return [int(hours * 3600) for hours in times], int(left * 3600)

    def begin(self):
        """Send all fits, then start the queue on the training machine."""
        for name in SAME:
            old = search.git("show", f"{self.commit}:{name}")
            if old != (search.REPO / name).read_bytes():
                raise search.Stop(f"{name} isn't that of the search")
        runs = [*self.runs()]
        times, left = self.seconds([run for run, _ in runs])
        folder, queue = (
            search.quote(path) for path in (self.gpu_folder, self.queue)
        )
        data = f"{self.list['data']}.jsonl"
        # The search sends these two again and again. A link keeps this copy.
        self.remote(
            f"umask 077; mkdir -p {queue} && cd {queue} && touch lock"
            " && flock -n lock true && cd .."
            f" && ln -f {data} documents.json {queue}"
        )
        files = self.files(data)
        for run, fit in runs:
            settings = search.recipe(self.spec, run).encode()
            made = hashlib.sha256(settings).hexdigest()
            if made != self.list["recipes"][run.name]:
                raise search.Stop(f"{run.key} has other settings")
            files[str(PurePosixPath(fit, "recipe.toml"))] = made
            path = self.gpu_folder / fit
            self.remote(f"umask 077; mkdir -p {search.quote(path)}")
            self.send(settings, path / "recipe.toml")
        plan = {
            "fits": {fit: s for (_, fit), s in zip(runs, times, strict=True)},
            "command": self.job(data, runs[0][0]),
            "files": files,
            "seconds": left,
        }
        text = json.dumps(plan, indent=1).encode()
        self.send(text, self.queue / "plan.json")
        self.send(SCRIPT.read_bytes(), self.queue / SCRIPT.name)
        name, digest = self.queue.name, hashlib.sha256(text).hexdigest()
        self.remote(
            f"cd {folder} && {{ setsid nohup python3 -I -B"
            f" {name}/{SCRIPT.name} {name} {digest}"
            f" >> {name}.out 2>&1 < /dev/null & }}"
        )

    def job(self, data, run):
        """Return the job that search.Lab.launch starts, as a list."""
        code = self.gpu_folder / f"code-{self.commit}"
        job = [
            *("taskset", "-c", self.site["cpus"]),
            *("flock", self.site["gpu_lock"], "bash"),
            *(code / "scripts" / "embedding-fit.sh", code),
            *(self.queue / data, self.site["base"]),
            *(self.queue / "documents.json", self.site["remote_python"]),
            *run.encoded,
        ]
        return [str(part) for part in job]

    def times(self):
        """Print the times that the training machine wrote."""
        writer = csv.DictWriter(sys.stdout, COLUMNS, lineterminator="\n")
        writer.writeheader()
        for run, fit in self.runs():
            path = self.gpu_folder / fit
            if len(state := self.state(path)) < 3:
                continue
            began, code, ended = state
            queued = self.remote(
                f"cat {search.quote(path / 'starter')} 2> /dev/null || true",
                stdout=subprocess.PIPE,
            ).stdout
            copy = self.folder / fit / "training-run.jsonl"
            made = [clock(copy.stat().st_mtime)] if copy.exists() else []
            who = ("queue", "after") if queued else ("search", "before")
            times = [run.key, 1, *who, clock(began), clock(ended), code, *made]
            writer.writerow(dict(zip(COLUMNS, times, strict=False)))


def clock(seconds):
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
