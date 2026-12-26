"""Run the recipe search of docs/PROTOCOL.md: one table, one row for each run.

The search is plain sequential code. A finished run is read from the table
instead of being repeated, so a restart continues where the last one stopped.
Fits and catalog vectors are made on the training machine. Questions and
grades stay on this host.
The search jobs on the training machine set two threads. Local scoring
inherits the thread settings of the caller.

After the fits of a stage, the search stops until all new top-ten results in
stage-N.rankings.jsonl have a grade. Then it scores the stage, once. On restart
the scorer, the saved inputs and the rankings must still match that score.
The current grade files may add judgments but must keep all the old ones.

Exit code 2 means that something has to happen first, such as grading. After
any other error, such as a lost connection, start the same command again:

    until python -m embedding.search run SITE.toml; do
        [ $? -ne 2 ] || break
        sleep 60
    done

"pilot" and "run" read a private file with absolute paths on both machines:

    ssh = ["ssh", ...]     # the command that reaches the training machine
    remote, base           # there: a work folder, the unchanged base model
    remote_python          # there: Python of the group "train"
    gpu_lock               # there: the lock file that all GPU jobs share
    cpus                   # there: the CPUs of the fits, such as "0,4". Other
                           # work on the same cores makes a fit slower.
    poll_seconds = 60
    folder                 # here: runs.csv, vectors and scores, mode 0700
    python = [...]         # here: Python of the group "cpu", with its limits
    local_base, inputs     # here: the base model, the output of
                           # embedding.inputs
    [data]                 # here: one training file for each name in
                           # round2.toml
    [set]                  # here: the validation set for embedding.score
    [finals]               # for embedding.finals, after the search
"""

import argparse
import csv
import fcntl
import json
import math
import os
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass
from itertools import combinations, product, takewhile
from pathlib import Path, PurePosixPath
from statistics import correlation, median

from embedding import inputs
from embedding.artifacts import private_file, sha256
from embedding.inputs import (
    full_question_hash,
    load_questions,
    question_hash,
    read_json,
)
from embedding.metrics import best, tied
from embedding.score import (
    MODEL,
    load_undecidable,
    scorer_sha256,
    set_files,
    set_hashes,
)
from embedding.train import FIXED, draw_negatives, known_documents

SPEC = Path(__file__).with_name("round2.toml")
REPO = Path(__file__).parents[1]
REFERENCE = "c2"
GRADES_MISSING = 3
EPOCHS = (1, 2, 3)
NO_PATHS = {"ssh", "cpus", "poll_seconds", "python", "server", "name"}
RUN_COLUMNS = ("run", "attempt", "stage", "name", "seed", "data", "stop_epoch")
SETTINGS = (
    "learning_rate",
    "temperature",
    "negatives",
    "batch_size",
    "document_tokens",
)
SCORES = tuple(
    f"{metric}_{epoch}"
    for metric in ("vector", "fused", "undecided")
    for epoch in EPOCHS
)
COLUMNS = (
    *RUN_COLUMNS,
    *SETTINGS,
    "status",
    "hours",
    "time_ratio",
    *SCORES,
    "commit",
    "spec_sha256",
)


@dataclass(frozen=True)
class Run:
    """One fit. Runs with the same name are the seeds of one recipe."""

    stage: int
    name: str
    seed: int
    data: str
    stop_epoch: int
    settings: dict

    @property
    def key(self):
        return f"s{self.stage}-{self.name}-{self.seed}"

    @property
    def encoded(self):
        """Epochs with catalog vectors: all while the stop is still open."""
        if not self.stage:
            return ("base",)
        return EPOCHS if self.stage in (1, 2) else (self.stop_epoch,)


class Stop(Exception):
    """Something outside the search has to happen before it can go on."""


def hypercube(rng, space, count):
    """Spread each setting evenly over its range, in a random order."""
    low, high = map(math.log, space["learning_rate"])
    width = (high - low) / count
    rates = [low + (i + rng.random()) * width for i in range(count)]
    columns = {"learning_rate": [float(f"{math.exp(x):.1e}") for x in rates]}
    for key in ("temperature", "negatives", "batch_size"):
        columns[key] = (space[key] * count)[:count]
    for values in columns.values():
        rng.shuffle(values)
    return columns


def largest_tie(columns):
    """Return the largest rank correlation between two settings."""
    return max(
        abs(correlation(a, b, method="ranked"))
        for a, b in combinations(columns.values(), 2)
    )


def draw(seed, space, count=16):
    """Draw the recipes: the least tied of 1,000 random Latin hypercubes.

    In a plain random draw of 16, two settings can move together by chance.
    """
    rng = random.Random(seed)
    cubes = [hypercube(rng, space, count) for _ in range(1000)]
    columns = min(cubes, key=largest_tie)
    return {
        f"r{i + 1:02}": {key: values[i] for key, values in columns.items()}
        for i in range(count)
    }


def subset(source, count, seed, output, with_negative=False):
    """Write a random part of a training file, in its old order.

    Each group of source and language keeps its share. A hard negative that
    the loss would mask doesn't count as one.
    """
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    rows = list(map(json.loads, lines))
    if with_negative:
        rows = draw_negatives(rows, known_documents(rows), 1, seed)
    rows = [
        (index, row)
        for index, row in enumerate(rows)
        if row["negatives"] or not with_negative
    ]
    if count > len(rows):
        raise ValueError(f"only {len(rows)} rows for a part of {count}")
    rng = random.Random(seed)
    rng.shuffle(rows)
    rows.sort(key=lambda item: (item[1]["source"], item[1]["language"]))
    # Equal steps through the sorted groups give each its share.
    start, step = rng.random(), len(rows) / count
    chosen = sorted(rows[int((i + start) * step)][0] for i in range(count))
    output.write_text("".join(lines[i] for i in chosen), encoding="utf-8")
    output.chmod(0o600)
    return sha256(output)


def expected_hours(spec, run):
    documents = (
        spec["data"][run.data]["pairs"]
        * (1 + run.settings["negatives"])
        * run.stop_epoch
    )
    cost = spec["cost"]
    return (
        documents / 1000 * cost["hours_per_1000_documents"]
        + len(run.encoded) * cost["hours_per_encoding"]
    )


def ranked(scores, recipes):
    """Rank the new recipes by their best epoch. Ties follow round2.toml."""

    def peak(name):
        values = scores[name].values()
        return max((v for v in values if v is not None), default=None)

    names = [name for name in recipes if name in scores and name != REFERENCE]
    ordered = []
    while names:
        choice = best(names, key=peak)
        ordered.append(choice)
        names.remove(choice)
    return ordered


def ablations(spec, final, stop):
    """Yield the four ablations, each as pairs to compare and new runs."""
    base = {**spec["fixed"], **spec["recipes"][final]}
    # Arm R has one mined negative for each query, so both sides get one.
    limit = {**base, "negatives": min(base["negatives"], 1)}
    changes = (
        (
            ("arm-r", "ours-cut"),
            {"arm-r": ("arm_r", limit), "ours-cut": ("ours_cut", limit)},
        ),
        (
            (final, "other-negatives"),
            {
                "other-negatives": (
                    "ours",
                    {**base, "negatives": 0 if base["negatives"] else 1},
                )
            },
        ),
        ((final, "people-only"), {"people-only": ("people", base)}),
        (
            (final, "192-tokens"),
            {"192-tokens": ("ours", {**base, "document_tokens": 192})},
        ),
    )
    for pair, arms in changes:
        yield (
            pair,
            [
                Run(5, name, seed, data, stop, settings)
                for name, (data, settings) in arms.items()
                for seed in spec["search"]["fit_seeds"]
            ],
        )


def shortlist(spec, stage, rows, arms):
    """Rank by the scores indexed by run and epoch, as in the search."""
    scores = {
        name: {
            epoch: arms[f"{row['run']}-e{epoch}"]["vector"]["ndcg_at_10"][
                "mean"
            ]
            for epoch in EPOCHS
        }
        for name, row in rows.items()
    }
    keep = spec["search"]["keep"] if stage == 1 else 1
    return ranked(scores, spec["recipes"])[:keep], scores


def search(spec, lab):
    """Follow sections 5 and 6 of the protocol up to the ablations."""
    first, *more = spec["search"]["fit_seeds"]
    recipes = spec["recipes"]

    def plan(stage, name, seed, data, stop=EPOCHS[-1]):
        settings = {**spec["fixed"], **recipes[name]}
        return Run(stage, name, seed, data, stop, settings)

    def stage(number, names, data):
        runs = {name: plan(number, name, first, data) for name in names}
        rows = {n: lab.run(run, n == REFERENCE) for n, run in runs.items()}
        rows = {name: row for name, row in rows.items() if row}
        arms = [
            (row, epoch, f"{name}-e{epoch}")
            for name, row in rows.items()
            for epoch in EPOCHS
        ]
        made = lab.score(f"stage-{number}", arms)["arms"]
        chosen, scores = shortlist(spec, number, rows, made)
        return rows, chosen, scores

    keep = spec["search"]["keep"]
    # The dearest case: stages 2 and 3 have the most hard negatives.
    dear = max(recipes, key=lambda name: recipes[name]["negatives"])
    most = [plan(1, name, first, "stage1") for name in recipes]
    most += [plan(2, n, first, "ours") for n in (REFERENCE, *[dear] * keep)]
    most += [plan(3, n, s, "ours") for n in (REFERENCE, dear) for s in more]
    if all(row["stage"] == "0" for row in lab.rows()) and not lab.fits(most):
        raise Stop("stages 1 to 3 may not fit into the budget")
    _, chosen, _ = stage(1, recipes, "stage1")
    full, (winner,), scores = stage(2, [REFERENCE, *chosen], "ours")
    stops = {
        name: best(EPOCHS, key=scores[name].__getitem__)
        for name in (REFERENCE, winner)
    }
    for name, row in full.items():
        lab.keep(row, stops.get(name))
    arms = []
    for name, stop in stops.items():
        rows = [lab.run(plan(3, name, s, "ours", stop), True) for s in more]
        arms += [(row, stop, name) for row in (full[name], *rows)]
    pairs = [(REFERENCE, winner), ("base", REFERENCE), ("base", winner)]
    final = decide(lab.score("stage-3", arms, pairs), (first, *more))
    run_ablations(spec, lab, final, stops[final], arms)
    return final


def decide(result, seeds):
    """Return the final recipe: the best new one, if its lead is clear."""
    lead = result["comparisons"][0]
    made = {(arm["recipe"], arm["seed"]) for arm in result["arms"].values()}
    needed = {*product((REFERENCE, lead["b"]), seeds)}
    if lead["a"] != REFERENCE or not needed <= made:
        raise Stop("stage 3 needs both recipes with all seeds")
    if lead["interval_95"] is None:
        return REFERENCE
    lower = lead["interval_95"][0]
    return lead["b"] if lower > 0 and not tied(lower) else REFERENCE


def replay(spec, stage, rows, old, new):
    """Repeat one choice on the same rankings with the final judgments."""
    fields = ("recipe", "seed", *MODEL, "query_prompt", "document_prompt")

    def identity(result):
        arms = result["arms"]
        models = {n: [arms[n][k] for k in fields] for n in arms}
        pairs = [(p["a"], p["b"], p["metric"]) for p in result["comparisons"]]
        fixed = result["set"]["sha256"].copy()
        fixed.pop("qrels")
        fixed.pop("undecidable", None)
        return result["rankings_sha256"], models, pairs, fixed

    if not old["rankings_sha256"] or identity(old) != identity(new):
        raise Stop("the two scores must use the same runs and comparisons")
    if stage == 3:
        seeds = spec["search"]["fit_seeds"]
        return [decide(old, seeds)], [decide(new, seeds)]
    before, _ = shortlist(spec, stage, rows, old["arms"])
    after, _ = shortlist(spec, stage, rows, new["arms"])
    return before, after


def run_ablations(spec, lab, final, stop, arms):
    arms = [arm for arm in arms if arm[2] == final]
    pairs = []
    full = False
    for pair, runs in ablations(spec, final, stop):
        full = full or not lab.fits(runs)
        made = [] if full else list(takewhile(bool, map(lab.run, runs)))
        if len(made) < len(runs):
            status = "omitted: no time" if full else "failed: seed missing"
            lab.add(" / ".join(pair), "1", status, stage=5)
            continue
        arms += [(row, stop, row["name"]) for row in made]
        pairs.append(pair)
    if pairs:
        lab.score("stage-5", arms, pairs)


def read_rows(table):
    """Read the attempts in the order in which the search recorded them."""
    if not table.exists():
        return []
    with table.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class Lab:
    """Make runs on the training machine and score them on this host."""

    def __init__(self, spec, site, spec_file=SPEC):
        self.spec, self.site = spec, site
        self.folder = Path(site["folder"])
        self.table = self.folder / "runs.csv"
        self.spec_file = spec_file
        self.spec_sha256 = sha256(spec_file)
        self.commit = clean_commit()
        self.gpu_folder = PurePosixPath(site["remote"])
        check_paths(site)

    def same_inputs(self):
        """Refuse other settings, another catalog and other questions."""
        files = {name: Path(path) for name, path in self.site["set"].items()}
        for name, key in (("corpus", "catalog"), ("metadata", "metadata")):
            if sha256(files[name]) != self.spec["sets"][f"{key}_sha256"]:
                raise Stop(f"{name} isn't the registered file")
        questions = load_questions(files["questions"])
        split = self.spec["splits"].get(question_hash(questions))
        if split != "validation":
            raise Stop("these aren't the registered validation questions")
        if full_question_hash(questions) != inputs.VALIDATION_SHA256:
            raise Stop("a family, a language or a target was changed")
        if any(
            row["stage"] != "0" and row["spec_sha256"] != self.spec_sha256
            for row in self.rows()
        ):
            raise Stop("round2.toml changed after the first fit")

    def rows(self):
        return read_rows(self.table)

    def attempts(self, run):
        return [row for row in self.rows() if row["run"] == run.key]

    def fits(self, runs):
        """Tell if there is time for those of these runs that need a fit."""
        budget = self.spec["budget"]
        used = sum(float(row["hours"]) for row in self.rows())
        hours = 0
        for run in runs:
            states = [row["status"] for row in self.attempts(run)]
            if states in ([], ["failed"]):
                hours += expected_hours(self.spec, run)
        return hours <= max(budget["hours"] - budget["reserve"] - used, 0)

    def run(self, run, needed=False):
        """Return the row of a finished run, or None if there won't be one."""
        rows = self.attempts(run)
        while not rows or rows[-1]["status"] != "done":
            if not rows or rows[-1]["status"] == "failed":
                twice = len(rows) == 2
                if twice or (run.stage and not self.fits([run])):
                    if not needed and (twice or run.stage == 5):
                        return None
                    reason = "failed twice" if twice else "is over the budget"
                    raise Stop(f"{run.key} {reason}")
                values = {key: getattr(run, key) for key in RUN_COLUMNS[2:]}
                values |= {k: run.settings.get(k, "") for k in SETTINGS}
                number = str(len(rows) + 1)
                rows.append(self.add(run.key, number, "started", **values))
            rows[-1] = self.follow(run, rows[-1])
        return rows[-1]

    def add(self, run, attempt, status, **values):
        """Write a new row. A fit has its row before it starts."""
        row = dict.fromkeys(COLUMNS, "") | values
        row |= {"run": run, "attempt": attempt, "status": status, "hours": 0}
        row |= {"commit": self.commit, "spec_sha256": self.spec_sha256}
        self.write(row)
        return row

    def follow(self, run, row):
        """Wait for a fit. Its hours are written before a later step fails."""
        if row["status"] == "started":
            code, hours = self.wait(run, row)
            row["status"] = "failed" if code else "fitted"
            row["hours"] = f"{hours:.4f}"
            self.write(row)
            print(json.dumps(row), flush=True)
        if row["status"] == "failed":
            self.keep(row, None)
            return row
        self.finish(run, row)
        row["status"] = "done"
        self.write(row)
        return row

    def finish(self, run, row):
        """Make what a score needs, and delete what nobody needs."""
        row["time_ratio"] = self.time_ratio(run, row)
        for epoch in run.encoded:
            self.encode_questions(row, epoch)
        if run.stage != 2:
            self.keep(row, run.stop_epoch if run.stage == 3 else None)

    def training_time(self, row):
        """Return the documents of a fit and the time of each step."""
        folder = self.folder / folder_name(row)
        log = self.gpu_folder / folder.name / "weights" / "training-run.jsonl"
        lines = self.fetch(log, folder).read_text(encoding="utf-8")
        start, *epochs = map(json.loads, lines.splitlines())
        documents = (start["pairs"] + start["negatives"]) * len(epochs)
        return documents, [s for item in epochs for s in item["step_seconds"]]

    def time_ratio(self, run, row):
        """Compare the training time of a fit with that of the pilot."""
        if not run.stage:
            return ""
        documents, seconds = self.training_time(row)
        cost = self.spec["cost"]["hours_per_1000_documents"]
        ratio = sum(seconds) / 3600 / (documents / 1000 * cost)
        if ratio > 1.1:
            print(f"{run.key} is slow: {ratio:.2f} times the pilot's time")
        return f"{ratio:.2f}"

    def keep(self, row, epoch):
        """Delete the checkpoints of a run, except for that of this epoch.

        Each has 1.1 GB. The vectors are on this host by then.
        """
        remote = self.gpu_folder / folder_name(row)
        self.remote(
            f"cd {quote(remote)} && rm -f documents-*.npy weights/*.tmp"
            " && find . -name '*.safetensors'"
            f" ! -name 'epoch-{epoch}.*' -delete"
        )

    def vectors(self, row, epoch):
        """Return the four files that a score needs."""
        return [
            self.folder / folder_name(row) / f"{texts}-{epoch}{suffix}"
            for texts in ("documents", "queries")
            for suffix in (".npy", ".receipt.jsonl")
        ]

    def write(self, *changed):
        """Add rows to the table, or replace those of the same attempts."""
        rows = [*self.rows(), *changed]
        rows = {(row["run"], row["attempt"]): row for row in rows}
        temporary = self.table.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, COLUMNS)
            writer.writeheader()
            writer.writerows(rows.values())
        temporary.replace(self.table)

    # Training machine. Only code, training pairs, catalog text and recipes
    # are ever sent.

    def remote(self, command, **options):
        return subprocess.run(
            [*self.site["ssh"], command], check=True, **options
        )

    def send(self, data, target):
        path = quote(target)
        command = f"umask 077; cat > {path}.tmp && mv {path}.tmp {path}"
        self.remote(command, input=data)

    def fetch(self, source, folder):
        folder.mkdir(mode=0o700, exist_ok=True)
        target = folder / source.name
        temporary = target.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            self.remote(f"cat {quote(source)}", stdout=stream)
        temporary.chmod(0o600)
        temporary.replace(target)
        return target

    def prepare(self):
        """Copy the public inputs and this commit to the training machine."""
        code = quote(self.gpu_folder / f"code-{self.commit}")
        self.remote(
            f"[ -d {code} ] || {{ umask 077; mkdir -p {code}.tmp"
            f" && tar -x -C {code}.tmp && mv {code}.tmp {code}; }}",
            input=git("archive", "HEAD", "embedding", "scripts"),
        )
        texts = Path(self.site["inputs"]) / "documents.json"
        files = {texts.name: (texts, self.spec["sets"]["documents_sha256"])}
        for name, path in self.site["data"].items():
            known = self.spec["data"][name]["sha256"]
            files[f"{name}.jsonl"] = (Path(path), known)
        for name, (path, known) in files.items():
            if sha256(path) != known:
                raise Stop(f"{name} isn't the registered file")
            self.send(path.read_bytes(), self.gpu_folder / name)

    def start(self, run, row, remote):
        self.remote(f"umask 077; mkdir -p {quote(remote)}")
        self.send(recipe(self.spec, run).encode(), remote / "recipe.toml")
        self.launch(
            row,
            "embedding-fit.sh",
            self.gpu_folder / f"{run.data}.jsonl",
            self.site["base"],
            self.gpu_folder / "documents.json",
            self.site["remote_python"],
            *run.encoded,
        )

    def launch(self, row, script, *args):
        """Start a script in the folder of an attempt, with this lock."""
        folder = quote(self.gpu_folder / folder_name(row))
        code = self.gpu_folder / f"code-{row['commit']}"
        job = [
            *("taskset", "-c", self.site["cpus"]),
            *("flock", self.site["gpu_lock"], "bash"),
            *(code / "scripts" / script, code, *args),
        ]
        # The job inherits the lock, so state() sees it from the first moment.
        self.remote(
            f"cd {folder} && exec 9> lock && flock -n 9 &&"
            f" {{ setsid nohup {shlex.join(map(str, job))}"
            " >> fit.log 2>&1 < /dev/null & }"
        )

    def state(self, remote):
        """Tell a running fit from one that ended, crashed or never began."""
        folder = quote(remote)
        command = (
            f"cd {folder} 2>/dev/null || exit 0;"
            " if ! flock -n lock true; then echo running; exit; fi;"
            " [ -f start ] || exit 0;"
            # A power cut can leave an empty file.
            " if [ -s start ]; then cat start; else stat -c %Y start; fi;"
            " [ -s exit ] && cat exit || echo 1 $(stat -c %Y fit.log)"
        )
        done = self.remote(command, stdout=subprocess.PIPE, text=True)
        return done.stdout.split()

    def wait(self, run, row):
        remote = self.gpu_folder / folder_name(row)
        if not self.state(remote):
            self.start(run, row, remote)
            time.sleep(self.site["poll_seconds"])
        while (state := self.state(remote)) == ["running"]:
            time.sleep(self.site["poll_seconds"])
        if not state:
            raise Stop(f"{run.key} didn't start")
        began, code, ended = map(int, state)
        return code, (int(ended) - began) / 3600

    # This host. Questions are encoded and scored here only.

    def encode_questions(self, row, epoch):
        files = self.vectors(row, epoch)
        if all(path.exists() for path in files):
            return
        local, output = files[0].parent, files[2]
        remote = self.gpu_folder / local.name
        for path in files[:2]:
            self.fetch(remote / path.name, local)
        output.unlink(missing_ok=True)
        base = Path(self.site["local_base"])
        weights = base / "model.safetensors"
        if epoch != "base":
            name = f"epoch-{epoch}.safetensors"
            weights = self.fetch(remote / "weights" / name, local)
        self.module(
            "embedding.encode",
            Path(self.site["inputs"]) / "queries.json",
            weights,
            base,
            output,
            "--device",
            "cpu",
        )
        if epoch != "base":
            weights.unlink()

    def module(self, name, *args):
        command = [*self.site["python"], "-B", "-m", name, *map(str, args)]
        return subprocess.run(command, cwd=REPO, check=True)

    def score(self, name, arms, pairs=()):
        """Score (row, epoch, recipe) arms once, when all have their grades.

        The scorer reads the private copies that will identify this score.
        """
        output = self.folder / f"{name}.json"
        if not output.exists():
            inputs = output.with_suffix(".toml")
            files = set_files(self.site["set"], REPO)
            copies = self.grade_files(name, files)
            self.copy_grades(name, files, copies)
            text = self.arms_file(arms, pairs, copies)
            inputs.write_text(text, encoding="utf-8")
            rankings = output.with_suffix(".rankings.jsonl")
            options = ("--rankings", rankings)
            try:
                self.module("embedding.score", inputs, output, *options)
            except subprocess.CalledProcessError as error:
                if error.returncode != GRADES_MISSING:
                    raise
                raise Stop(f"grade {rankings}, then start again") from error
        result = self.result(name)
        self.fill(result["arms"], arms)
        return result

    def result(self, name):
        """Use a validation score only with the same scorer and inputs."""
        result = read_json(self.folder / f"{name}.json")
        if result["descriptive"] or result["set"]["split"] != "validation":
            raise Stop(f"{name}.json isn't a score of the validation set")
        if result.get("scorer_sha256") != scorer_sha256(REPO / "embedding"):
            raise Stop(f"{name}.json was made by another or unknown scorer.")
        recorded = {
            **result["set"].get("sha256", {}),
            "rankings": result.get("rankings_sha256"),
        }
        try:
            files = set_files(self.site["set"], REPO)
            used = {key: files[key] for key in recorded if key in files}
            copies = self.grade_files(name, used)
            # Also finish the copies if the last start stopped between them.
            if not all(path.exists() for path in copies.values()):
                self.copy_grades(name, files, copies, recorded)
            # An older set may not have had a file for undecided results.
            fixed = {k: v for k, v in files.items() if k != "undecidable"}
            current = set_hashes(fixed | copies, self.spec_file)
            ranks = self.folder / f"{name}.rankings.jsonl"
            current["rankings"] = sha256(ranks)
            for key in sorted(current.keys() | recorded.keys()):
                if current.get(key) != recorded.get(key):
                    raise Stop(f"The {key} input of {name}.json has changed.")
            saved, present = self.grades(copies), self.grades(files)
        except FileNotFoundError as error:
            raise Stop(f"An input of {name}.json is missing.") from error
        for pair, grade in saved.items():
            if present.get(pair) != grade:
                key = "undecidable" if grade == "undecided" else "qrels"
                raise Stop(f"A {key} judgment used by {name}.json changed.")
        return result

    def grade_files(self, name, files):
        """Name the copies of a stage. The end .gz tells how to read a file."""
        copies = {}
        for key in files.keys() & {"qrels", "undecidable"}:
            end = ".gz" if files[key].suffix == ".gz" else ""
            copies[key] = self.folder / f"{name}.{key}{end}"
        return copies

    def copy_grades(self, name, files, copies, recorded=None):
        """Copy both files. For an old score, only the bytes that it used."""
        with tempfile.TemporaryDirectory(dir=self.folder) as folder:
            for key, target in copies.items():
                path = Path(folder) / target.name
                shutil.copyfile(private_file(files[key]), path)
                path.chmod(0o600)
                if recorded is not None and sha256(path) != recorded[key]:
                    raise Stop(
                        f"Restore the original {key} file for {name}"
                        " and restart before adding new grades."
                    )
            for target in copies.values():
                (Path(folder) / target.name).replace(target)

    def grades(self, paths):
        """Read one judgment per question and dataset, ignoring file order."""
        grades = {}
        lines = private_file(paths["qrels"]).read_text(encoding="utf-8")
        for line in lines.splitlines():
            fields = line.split()
            if len(fields) != 4:
                raise Stop("invalid grade in qrels")
            key, _, dataset, grade = fields
            if (key, dataset) in grades or grade not in {"0", "1", "2"}:
                raise Stop("invalid or repeated grade in qrels")
            grades[key, dataset] = grade
        for key, ids in load_undecidable(paths.get("undecidable")).items():
            for dataset in ids:
                if (key, dataset) in grades:
                    raise Stop("a result is both graded and undecided")
                grades[key, dataset] = "undecided"
        return grades

    def arms_file(self, arms, pairs, copies):
        """Write the input of embedding.score, with the base as first arm."""
        base = next(row for row in self.rows() if row["status"] == "done")
        arms = [(base, "base", "base"), *arms]
        for row, epoch, _ in arms:
            if not all(path.exists() for path in self.vectors(row, epoch)):
                raise Stop(f"vectors of {row['run']} are missing")
        tables = [
            {
                "name": f"{row['run']}-e{epoch}",
                "recipe": recipe_name,
                "seed": int(row["seed"]),
                "documents": str(self.vectors(row, epoch)[0]),
                "queries": str(self.vectors(row, epoch)[2]),
            }
            for row, epoch, recipe_name in arms
        ]
        values = {**self.site["set"], "comparisons": list(pairs)}
        values.update({key: str(path) for key, path in copies.items()})
        return "\n".join(
            [
                toml_table("[set]", values),
                *(toml_table("[[arm]]", table) for table in tables),
            ]
        )

    def fill(self, scores, arms):
        """Add the scores of these arms to the table, which has 3 epochs."""
        arms = [arm for arm in arms if arm[1] in EPOCHS]
        for row, epoch, _ in arms:
            arm = scores[f"{row['run']}-e{epoch}"]
            row[f"vector_{epoch}"] = arm["vector"]["ndcg_at_10"]["mean"]
            row[f"fused_{epoch}"] = arm["fused"]["ndcg_at_10"]["mean"]
            row[f"undecided_{epoch}"] = arm["undecidable_top10"]
        self.write(*(row for row, *_ in arms))


def clean_commit():
    """Return the commit that has the code and the settings of this run."""
    if git("status", "--porcelain"):
        raise Stop("commit all changes first: each result names its commit")
    return git("rev-parse", "HEAD").decode().strip()


def check_paths(site):
    """Refuse a relative path or a space, also in the tables of the file."""
    for name in site.keys() - NO_PATHS:
        if isinstance(site[name], dict):
            check_paths(site[name])
        elif site[name].split() != [site[name]] or site[name][0] != "/":
            raise Stop(f"{name} isn't an absolute path without spaces")


def folder_name(row):
    """The commit fixes the code and the settings of a fit."""
    return f"{row['run']}-a{row['attempt']}-{row['commit'][:12]}"


def toml_table(head, values):
    lines = [
        f"{json.dumps(key) if '.' in key else key} = {json.dumps(value)}"
        for key, value in values.items()
    ]
    return "\n".join([head, *lines]) + "\n"


def quote(path):
    return shlex.quote(str(path))


def git(*args):
    return subprocess.run(
        ["git", *args], cwd=REPO, check=True, stdout=subprocess.PIPE
    ).stdout


def recipe(spec, run):
    """Write the training settings of one run."""
    data = spec["data"][run.data]
    values = {
        "pairs": data["pairs"],
        "pairs_sha256": data["sha256"],
        "seed": run.seed,
        "stop_epoch": run.stop_epoch,
        "ablation": run.stage == 5,
        **run.settings,
    }
    return toml_table("[training]", values)


def pilot(spec, lab):
    """Measure the speed and encode the unchanged base. No score is made."""
    settings = {**spec["fixed"], **spec["recipes"][REFERENCE], "negatives": 1}
    run = Run(0, "pilot", 0, "stage1", 1, settings)
    row = lab.run(run, needed=True)
    documents, seconds = lab.training_time(row)
    # The median, because other jobs on the machine can slow down some steps.
    fit = median(seconds) * len(seconds) / 3600
    rest = float(row["hours"]) - sum(seconds) / 3600
    print(f"hours_per_1000_documents = {fit / documents * 1000:.4f}")
    print(f"hours_per_encoding = {rest:.4f}")


def check(spec_file, lab):
    """Refuse a start with open or changed settings."""
    if '"TODO' in spec_file.read_text(encoding="utf-8"):
        raise Stop("round2.toml still has open settings")
    spec = lab.spec
    drawn = draw(spec["search"]["recipe_seed"], spec["space"])
    c2 = spec["recipes"].get(REFERENCE)
    if spec["recipes"] != {REFERENCE: c2, **drawn}:
        raise Stop("the recipes aren't c2 and the drawn ones")
    if spec["fixed"] != {**FIXED, "microbatch_size": 4, "query_tokens": 96}:
        raise Stop("a fixed setting differs from the protocol")
    lab.same_inputs()


def work(command, spec, site):
    lab = Lab(spec, tomllib.loads(site.read_text(encoding="utf-8")))
    with (lab.folder / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if command == "run":
            check(SPEC, lab)
        lab.prepare()
        if command == "pilot":
            pilot(spec, lab)
        else:
            print(f"final recipe: {search(spec, lab)}")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("draw", help="print the recipes of the random search")
    part = commands.add_parser("subset", help="write a random part of a file")
    part.add_argument("source", type=Path)
    part.add_argument("count", type=int)
    part.add_argument("output", type=Path)
    part.add_argument("--with-negative", action="store_true")
    for name in ("pilot", "run"):
        commands.add_parser(name).add_argument("site", type=Path)
    args = parser.parse_args()
    spec = tomllib.loads(SPEC.read_text(encoding="utf-8"))
    seed = spec["search"]["recipe_seed"]
    if args.command == "draw":
        for name, values in draw(seed, spec["space"]).items():
            pairs = ", ".join(f"{key} = {v}" for key, v in values.items())
            print(f"{name} = {{ {pairs} }}")
        return
    if args.command == "subset":
        seed = spec["search"]["subset_seed"]
        options = (seed, args.output, args.with_negative)
        print(subset(args.source, args.count, *options))
        return
    try:
        work(args.command, spec, args.site)
    except Stop as error:
        print(error, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
