"""Score the final models: stage 4 of docs/PROTOCOL.md.

"build" makes the 8-bit models and the catalog vectors on the training machine,
copies them to this host and prints embedding/final.toml. In between, it trains
the projection. As in the search, new results of that need a grade first. It
reads the private file of embedding.search, with one more table:

    [finals]
    models             # here: a folder, mode 0700. base-0/model.gguf and
                       # c1-0/model.gguf in it are the two older models.
    public             # here: the output of embedding.public_check, together
                       # with that of embedding.inputs
    similar, larger    # there: the two other encoders
    converter, llama   # there: the two archives of [export] in round2.toml

"run" is the same command for every set. The name of the output decides which
models and comparisons final.toml plans for it. After a check of all files, it
encodes the questions on this host, one by one and without network. The first
call only writes the rankings and ends with status 3. After the grading, the
same command scores exactly these rankings, or ends with status 3 again if a
result has no grade. If there are new grades, "--grading" names the files that
they come from. Once there is a score, "run" only prints it. docs/FINAL.md has
all steps. "run" needs Python of the group "cpu", and another private file:

    models             # the folder from above
    python = [...]     # Python of the group "cpu", with nice 19 and its CPUs
    server = [...]     # llama-server of the registered release, for a CPU
    [encoders]
    base               # the base model
    similar, larger    # only for dev-fp32.json
    [set]              # the set for embedding.score

A journal in the home folder has a line for each start of a run, for its
rankings, for the files behind its score, and for the score. The scorer,
final.toml and the output of a run stay the same from its first line on, and so
does the commit, unless "--repaired" is given. If a run ended while it scored,
the next one stops. With "--repaired" it takes the score that is there, or
scores the same files again if there is none.
All else that "run" writes stands next to the output, in a folder with the hash
of final.toml in its name. Deleting it removes every copy of a question. This
program knows no path of the test set and can't decrypt it.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from statistics import median_low

from embedding import projection
from embedding.artifacts import (
    jsonl,
    private_directory,
    sha256,
    sync,
    write_jsonl,
)
from embedding.holm import (
    FINAL,
    JOURNALS,
    load_result,
    load_results,
    planned,
    planned_arms,
)
from embedding.inputs import (
    digest,
    document_texts,
    payload,
    query_texts,
    read_json,
)
from embedding.merge_votes import read_votes
from embedding.metrics import DEPTH, best
from embedding.score import (
    UNGRADED,
    QuestionSet,
    load_rankings,
    load_vectors,
    rank_all,
    score_set,
    scorer_sha256,
    top_tens,
)
from embedding.search import (
    REFERENCE,
    REPO,
    SPEC,
    Lab,
    Run,
    Stop,
    check_paths,
    clean_commit,
    decide,
    folder_name,
    quote,
    toml_table,
)

OLDER = ("base", "c1")
OTHERS = ("similar", "larger")
PUBLIC_FILES = {
    "questions": "questions.json",
    "qrels": "qrels.txt",
    "corpus": "corpus.json",
    "metadata": "metadata.json",
}
# CPU encoding refuses to start where it can reach a network.
NO_NETWORK = (
    *("unshare", "--map-root-user", "--net", "sh", "-c"),
    'ip link set lo up && exec "$@"',
    "sh",
)


def label(arm):
    """Name the folder of a model."""
    kind = "" if arm["format"] == "q8_0" else "-fp32"
    return f"{arm['recipe']}-{arm['seed']}{kind}"


def plan(final, ablations):
    """Return the result files of the report with their set, and the groups."""
    others = ["bm25", "c1", *({REFERENCE} - {final})]
    gain = [("base", final)]
    test = [(name, final) for name in others]
    results = {
        "test.json": "test",
        "dev.json": "dev",
        "dev-fp32.json": "dev",
        "public.json": "public",
    }
    groups = {
        "primary": {"test.json": gain},
        "baselines": {
            "test.json": test,
            "dev.json": gain + test,
            "dev-fp32.json": [
                (name, final) for name in (*OTHERS, "projection")
            ],
            "public.json": gain,
        },
    }
    if ablations:
        results["stage-5.json"] = "validation"
        groups["ablations"] = {"stage-5.json": ablations}
    return results, groups


class Finals(Lab):
    """Make the files of the final models. Finished files stay."""

    def __init__(self, spec, site):
        super().__init__(spec, site, SPEC)
        self.same_inputs()
        self.paths = site["finals"]
        self.models = private_directory(Path(self.paths["models"]))
        done = [row for row in self.rows() if row["status"] == "done"]
        self.pilot = done[0]
        stage = self.result("stage-3")
        self.final = decide(stage, spec["search"]["fit_seeds"])
        self.finalists, scores = [], {}
        for name, arm in stage["arms"].items():
            run, _, epoch = name.rpartition("-e")
            if arm["recipe"] in (REFERENCE, self.final):
                (row,) = [row for row in done if row["run"] == run]
                self.finalists.append((row, epoch, arm["weights_sha256"]))
            if arm["recipe"] == self.final:
                scores[arm["seed"]] = arm["vector"]["ndcg_at_10"]["mean"]
        self.median_seed = median_seed(scores, spec["search"]["fit_seeds"])
        self.pairs = list(jsonl(Path(site["data"]["ours"])))
        # The projection sees the texts and the token limits of the recipes.
        limits = (spec["fixed"][f"{x}_tokens"] for x in ("query", "document"))
        texts = projection.pair_texts(self.pairs)
        self.pair_texts = dict(zip(limits, texts, strict=True))

    def checkpoint(self, row, epoch):
        weights = self.gpu_folder / folder_name(row) / "weights"
        return weights / f"epoch-{epoch}.safetensors"

    def jobs(self):
        """List for the training machine: a model, its source, its texts."""
        pairs = (f"pairs_{limit}" for limit in self.pair_texts)
        yield "base-0-fp32", self.site["base"], *pairs
        yield "base-0", "base-0.gguf", "documents", "public"
        yield "c1-0", "c1-0.gguf", "documents"
        for row, epoch, _ in self.finalists:
            texts = ["documents", "public"][: 1 + (row["name"] == self.final)]
            source = self.checkpoint(row, epoch)
            yield f"{row['name']}-{row['seed']}", source, *texts
        for name in OTHERS:
            yield f"{name}-0-fp32", self.paths[name], f"documents-{name}"

    def fp32(self):
        """List the models of the search that are scored in full precision."""
        yield "base-0-fp32", self.pilot, "base", None
        for row, epoch, known in self.finalists:
            if row["name"] == self.final:
                yield f"{self.final}-{row['seed']}-fp32", row, epoch, known

    def texts(self):
        """Return the texts for the training machine, all of public data."""
        corpus = read_json(Path(self.site["set"]["corpus"]))
        public = Path(self.paths["public"]) / "documents.json"
        files = {"public.json": public.read_bytes()}
        files["documents.json"] = payload(document_texts(corpus)[0])
        for name in OTHERS:
            template = self.spec["baselines"][name]["document_prompt"]
            texts, _ = document_texts(corpus, template)
            files[f"documents-{name}.json"] = payload(texts)
        for limit, texts in self.pair_texts.items():
            files[f"pairs_{limit}.json"] = payload(texts)
        return files

    def sums(self, sent):
        """List the hash of each file that the job reads, for sha256sum."""
        export, old = self.spec["export"], self.spec["baselines"]
        base = PurePosixPath(self.site["base"])
        files = {
            self.paths["converter"]: export["converter_sha256"],
            self.paths["llama"]: export["llama_cpp_sha256"],
            base / "tokenizer.json": export["vocabulary_sha256"],
        }
        for row, epoch, known in self.finalists:
            files[self.checkpoint(row, epoch)] = known
        for name in OLDER:
            files[f"{name}-0.gguf"] = old[name]["q8_0_sha256"]
        for name, data in sent.items():
            files[name] = hashlib.sha256(data).hexdigest()
        return "".join(f"{known}  {path}\n" for path, known in files.items())

    def make(self):
        """Run the job on the training machine and return its folder there.

        Its name has the hash of all that it reads, so with another input it
        is another job. As in the search, it gets a second attempt.
        """
        jobs = "".join(f"{' '.join(map(str, job))}\n" for job in self.jobs())
        self.sent = {**self.texts(), "jobs.txt": jobs.encode()}
        sums = self.sums(self.sent).encode()
        self.sent["files.sha256"] = sums
        name = f"finals-{hashlib.sha256(sums).hexdigest()[:12]}"
        row = self.run(Run(4, name, 0, "", 0, {}), needed=True)
        return self.gpu_folder / folder_name(row)

    def fits(self, runs):
        """The budget keeps hours free for this stage."""
        return True

    def keep(self, row, epoch):
        """Delete nothing in this stage."""

    def wait(self, run, row):
        """Wait for the job, or train a projection here.

        If its folder exists before that, this attempt has crashed.
        """
        if run.data != "ours":
            return super().wait(run, row)
        folder = self.folder / folder_name(row)
        if folder.exists():
            return 1, 0
        folder.mkdir(mode=0o700)
        fixed = (self.pairs, self.frozen, self.identity)
        projection.train(*fixed, run.settings, folder)
        return 0, 0

    def finish(self, run, row):
        """Apply a projection after each epoch. The job has no epochs."""
        base = self.vectors(self.pilot, "base")
        for epoch in range(1, run.stop_epoch + 1):
            documents, _, queries, _ = self.vectors(row, epoch)
            matrix = documents.with_name(f"epoch-{epoch}.safetensors")
            projection.apply(matrix, base[0], documents)
            projection.apply(matrix, base[2], queries)

    def project(self):
        """Train the projection with each rate, and keep the best epoch.

        The validation set decides, as for the recipes.
        """
        self.frozen, receipts = {}, []
        for limit, texts in self.pair_texts.items():
            path = self.models / "base-0-fp32" / f"pairs_{limit}.npy"
            vectors, receipt = load_vectors(path, texts)
            self.frozen[limit] = texts, vectors
            receipts.append(receipt)
        known = self.spec["data"]["ours"]["sha256"]
        self.identity = {"pairs_sha256": known, "vectors": receipts}
        shared = projection.recipe(self.spec, self.final)
        # Other vectors or another final recipe give another name.
        name = f"projection-{digest([self.identity, shared])[:12]}"
        arms = []
        for rate in self.spec["baselines"]["projection"]["learning_rate"]:
            config = {**shared, "learning_rate": rate}
            seed, stop = config["seed"], config["stop_epoch"]
            run = Run(4, f"{name}-{rate}", seed, "ours", stop, config)
            row = self.run(run, needed=True)
            arms += [(row, e, f"{rate}-e{e}") for e in range(1, stop + 1)]
        scores = self.score(name, arms)["arms"]

        def quality(arm):
            score = scores[f"{arm[0]['run']}-e{arm[1]}"]
            return score["vector"]["ndcg_at_10"]["mean"]

        row, epoch, _ = best(arms, key=quality)
        vectors, receipt = self.vectors(row, epoch)[:2]
        folder = self.models / "projection-0-fp32"
        folder.mkdir(mode=0o700, exist_ok=True)
        shutil.copy(vectors, folder / "documents.npy")
        shutil.copy(receipt, folder / "documents.receipt.jsonl")
        matrix = vectors.with_name(f"epoch-{epoch}.safetensors")
        shutil.copy(matrix, folder / "model.safetensors")
        self.projection = f"{name}.json"

    def start(self, run, row, remote):
        folder = quote(remote)
        self.remote(f"umask 077; mkdir -p {folder}")
        for name in OLDER:
            model = self.models / f"{name}-0" / "model.gguf"
            self.send(model.read_bytes(), remote / f"{name}-0.gguf")
        for name, data in self.sent.items():
            self.send(data, remote / name)
        self.remote(f"cd {folder} && sha256sum --check --quiet files.sha256")
        self.launch(
            row,
            "embedding-final.sh",
            self.gpu_folder / "finals",
            self.site["remote_python"],
            self.site["base"],
            self.paths["converter"],
            self.paths["llama"],
            self.spec["export"]["name"],
        )

    def copy(self, source, target, known):
        """Fetch a file, unless the one with this hash is already here."""
        if not target.exists() or sha256(target) != known:
            self.fetch(source, target.parent).replace(target)
            if sha256(target) != known:
                raise Stop(f"{source} isn't what its receipt says")

    def collect(self, remote):
        """Copy the models and the catalog vectors to this host."""
        for name, _, *texts in self.jobs():
            there, here = remote / name, self.models / name
            for text in texts:
                kind = text.partition("-")[0]
                receipt = self.fetch(there / f"{kind}.receipt.jsonl", here)
                (made,) = jsonl(receipt)
                files = {f"{kind}.npy": made["vectors_sha256"]}
                if not name.endswith("-fp32"):
                    files["model.gguf"] = made["weights_sha256"]
                for file, known in files.items():
                    self.copy(there / file, here / file, known)
        # The search has already made these vectors.
        for name, row, epoch, known in self.fp32():
            folder = self.models / name
            folder.mkdir(mode=0o700, exist_ok=True)
            vectors, receipt = self.vectors(row, epoch)[:2]
            shutil.copy(vectors, folder / "documents.npy")
            shutil.copy(receipt, folder / "documents.receipt.jsonl")
            if known:
                source = self.checkpoint(row, epoch)
                self.copy(source, folder / "model.safetensors", known)

    def arm(self, name, checkpoint=None):
        """Describe a model by the receipt of its catalog vectors."""
        recipe, seed = name.removesuffix("-fp32").rsplit("-", 1)
        folder = self.models / name
        (receipt,) = jsonl(folder / "documents.receipt.jsonl")
        arm = {"recipe": recipe, "seed": int(seed)}
        for key in ("format", "weights_sha256", "vocabulary_sha256"):
            arm[key] = receipt[key]
        if checkpoint:
            arm["checkpoint_sha256"] = checkpoint
        baseline = self.spec["baselines"].get(recipe, {})
        for key in ("query_prompt", "document_prompt"):
            if key in baseline:
                arm[key] = baseline[key]
        return arm

    def arms(self):
        """List the models of the test run, then those in full precision."""
        old = self.spec["baselines"]
        served = [self.arm(f"{n}-0", old[n]["sha256"]) for n in OLDER]
        for row, _, known in self.finalists:
            served.append(self.arm(f"{row['name']}-{row['seed']}", known))
        full = [f"{name}-0-fp32" for name in OTHERS]
        full += [name for name, *_ in self.fp32()]
        # The last one, because it multiplies the vectors of the base.
        full.append("projection-0-fp32")
        return served, list(map(self.arm, full))

    def final_toml(self, test_questions, dev_questions):
        """Name all models, input files, result files and comparisons."""
        stages = [f"stage-{number}.json" for number in (1, 2, 3)]
        stages.append(self.projection)
        served, full = self.arms()
        made = {"test.json": served, "dev-fp32.json": full}
        rows = []
        if (self.folder / "stage-5.json").exists():
            stages.append("stage-5.json")
            stage = self.result("stage-5")
            made["stage-5.json"] = stage["arms"].values()
            rows = stage["comparisons"]
        results, groups = plan(self.final, [(r["a"], r["b"]) for r in rows])
        for name, arms in made.items():
            check_seeds(name, arms, planned(groups, name), self.spec)
        sets, public = self.spec["sets"], Path(self.paths["public"])
        catalog = {
            "corpus": sets["catalog_sha256"],
            "metadata": sets["metadata_sha256"],
        }
        known = {name: sha256(public / f) for name, f in PUBLIC_FILES.items()}
        product = {"recipe": self.final, "seed": self.median_seed}
        tables = [
            ("", {"settings_sha256": self.spec_sha256}),
            ("[search]", {n: sha256(self.folder / n) for n in stages}),
            ("[product]", product),
            ("[test.sha256]", {"questions": test_questions, **catalog}),
            ("[dev.sha256]", {"questions": dev_questions, **catalog}),
            ("[public.sha256]", known),
            *(("[[test.arm]]", arm) for arm in served),
            *(("[[dev-fp32.arm]]", arm) for arm in full),
            ("[results]", results),
            *((f"[groups.{name}]", files) for name, files in groups.items()),
        ]
        return "\n".join(toml_table(*table) for table in tables)


def median_seed(scores, seeds):
    """Take the first seed tied with the median, or the first if none has one.

    The order is that of round2.toml.
    """
    measured = [scores[s] for s in seeds if scores[s] is not None]
    middle = median_low(measured) if measured else 0

    def closeness(seed):
        return None if scores[seed] is None else -abs(scores[seed] - middle)

    return best(seeds, closeness)


def check_seeds(name, arms, pairs, spec):
    """Each compared recipe needs each of its seeds, once.

    A baseline has one fit, and its seed is 0.
    """
    named = {recipe for pair in pairs for recipe in pair} - {"bm25"}
    seeds = spec["search"]["fit_seeds"]
    wanted = [
        (recipe, seed)
        for recipe in named
        for seed in ([0] if recipe in spec["baselines"] else seeds)
    ]
    made = [(a["recipe"], a["seed"]) for a in arms if a["recipe"] in named]
    if sorted(made) != sorted(wanted):
        raise Stop(f"{name} needs each seed of each compared recipe once")


def planned_run(final, questions, job, output):
    """Return the models and comparisons of an output, or refuse the run.

    This comes first, so a wrong file is found before a question is encoded.
    """
    pairs = planned(final["groups"], output.name)
    arms = planned_arms(final, output.name)
    split = questions.split
    if split is None or final["results"].get(output.name) != split or not arms:
        raise Stop(f"{output.name} isn't planned for these questions")
    check_seeds(output.name, arms, pairs, questions.settings)
    known = {"settings": final["settings_sha256"], **final[split]["sha256"]}
    for name, value in known.items():
        if questions.summary["sha256"][name] != value:
            raise Stop(f"{name} isn't the file in final.toml")
    for arm in arms:
        if sha256(weights_of(job, arm)) != arm["weights_sha256"]:
            raise Stop(f"{label(arm)} isn't the model in final.toml")
    return arms, pairs


def weights_of(job, arm):
    folder = Path(job["models"]) / label(arm)
    if arm["format"] == "q8_0":
        return folder / "model.gguf"
    # The final recipe has a checkpoint, the other encoders have their folder.
    folder = Path(job["encoders"].get(arm["recipe"], folder))
    return folder / "model.safetensors"


def encode(job, arm, questions, folder):
    """Encode the questions with one model, unless this is already done."""
    texts = folder / f"{label(arm)}.json"
    output = texts.with_suffix(".npy")
    if output.exists() and output.with_suffix(".receipt.jsonl").exists():
        return output
    output.unlink(missing_ok=True)
    if arm["recipe"] == "projection":
        base = folder / "base-0-fp32.npy"
        projection.apply(weights_of(job, arm), base, output)
        return output
    prompt = arm.get("query_prompt")
    texts.write_bytes(payload(query_texts(questions, prompt)))
    weights = weights_of(job, arm)
    base = Path(job["encoders"]["base"])
    if arm["format"] == "q8_0":
        command = ["embedding.retrieve", "cpu", texts, weights]
        command += [base / "tokenizer.json", output, "--batch", 1]
        command += ["--port", 38868, "--server", *job["server"]]
    else:
        other = ["--baseline", arm["recipe"]] if prompt else []
        base = weights.parent if prompt else base
        command = ["embedding.encode", texts, weights, base, output]
        command += ["--device", "cpu", *other]
    command = [*NO_NETWORK, *job["python"], "-B", "-m", *map(str, command)]
    subprocess.run(command, cwd=REPO, check=True)
    return output


def encode_all(job, arms, questions, folder):
    """Return the arms with the files of their vectors."""
    folder.mkdir(mode=0o700, exist_ok=True)
    private_directory(folder)
    texts = "public" if questions.split == "public" else "documents"
    return [
        {
            "name": label(arm),
            **arm,
            "documents": Path(job["models"]) / label(arm) / f"{texts}.npy",
            "queries": encode(job, arm, questions.questions, folder),
        }
        for arm in arms
    ]


@contextlib.contextmanager
def journal(identity):
    """Lock the journal of a question set. Give its lines and a writer.

    A line is on the disk before the program goes on.
    """
    folder = Path.home() / JOURNALS
    folder.mkdir(mode=0o700, exist_ok=True)
    path = private_directory(folder) / f"{identity}.jsonl"
    with path.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        sync(path)
        sync(folder)
        stream.seek(0)

        def write(**line):
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            print(json.dumps({"time": now, **line}), file=stream, flush=True)
            os.fsync(stream.fileno())

        yield list(map(json.loads, stream)), write


class Record:
    """The lines of one run in the journal of its question set."""

    def __init__(self, lines, write, commit, repaired, **this):
        self.write, self.this = write, {"commit": commit, **this}
        self.lines = [x for x in lines if this.items() <= x.items()]
        self.alone, self.repaired = self.lines == lines, repaired

    def last(self, state):
        found = [line for line in self.lines if line["state"] == state]
        return found[-1] if found else None

    def note(self, state, **more):
        line = {"state": state, **self.this, **more}
        self.write(**line)
        self.lines.append(line)

    def start(self):
        """Go on with the commit of the last start, or after a decision."""
        commits = [line["commit"] for line in self.lines]
        changed = commits and commits[-1] != self.this["commit"]
        if changed and not self.repaired:
            raise Stop("another commit has started this run")
        self.note("repaired" if self.repaired else "started")


def write_rankings(questions, made, path):
    """Write the file that the scorer will write, without a score."""
    systems, _ = rank_all(questions, made)
    rows = (
        {
            "key": key,
            "ranks": {name: r[place][:DEPTH] for name, r in systems.items()},
        }
        for place, key in enumerate(questions.keys)
    )
    write_jsonl(path, rows)


def grade_hashes(questions):
    known = questions.summary["sha256"]
    return {k: known[k] for k in ("qrels", "undecidable") if k in known}


def without_grade(questions, rankings):
    """Count the top-ten results and the targets that still need a grade."""
    tens = top_tens(load_rankings(rankings, questions.keys).values())
    rows = zip(tens, questions.questions, strict=True)
    found = [ten | question["targets"] for ten, question in rows]
    return sum(len(new) for new, _ in questions.without_grade(found))


def check_votes(questions, qrels, grading):
    """Stop if the grades aren't those that all votes give."""
    votes = read_votes(qrels)
    found = {
        (key, name): grade
        for key, graded in questions.grades.items()
        for name, grade in graded.items()
    }
    for key, names in questions.undecidable.items():
        found |= {(key, name): None for name in names}
    # Without a pool, a set can have grades of people and no votes.
    if (votes or grading) and found != {
        pair: row["grade"] for pair, row in votes.items()
    }:
        raise Stop("the grades aren't those of grades.jsonl: merge them again")


def note_inputs(questions, staged, record, grading):
    """Write into the journal what will be scored, or stop if it's unclear."""
    ranked, before = record.last("ranked"), record.last("scoring")
    files = {
        "rankings_sha256": ranked["rankings_sha256"],
        "grades_sha256": grade_hashes(questions),
        "grading_sha256": {str(path): sha256(path) for path in grading},
    }
    if files["grades_sha256"] != ranked["grades_sha256"] and not grading:
        raise Stop("there are new grades: --grading must name their files")
    if before and not record.repaired:
        raise Stop(
            f"the run that began to score at {before['time']} has no result: "
            f"look at the end of the journal and at {staged.parent}"
        )
    if staged.exists() and not before:
        raise Stop(f"the journal has no start of the score in {staged}")
    if before and not files.items() <= before.items():
        raise Stop("the run that began to score had other files")
    record.note("scoring", **files)


def score_ranked(questions, made, pairs, folder, output, record, grading):
    """Score the rankings that were graded, and no others, once.

    The rankings are compared before the first metric is computed. The scorer
    writes the score in one step under its name in the folder of the run. If
    it's there after a crash, it is the only score. The journal has its hash
    before it gets its place.
    """
    rankings, staged = folder / "rankings.jsonl", folder / output.name
    graded = record.last("ranked")["rankings_sha256"]
    with tempfile.TemporaryDirectory(dir=folder) as temporary:
        fresh = Path(temporary, rankings.name)
        write_rankings(questions, made, fresh)
        if not rankings.exists() or not (
            graded == sha256(rankings) == sha256(fresh)
        ):
            raise Stop(f"{rankings} is gone, or these weren't graded")
        if count := without_grade(questions, rankings):
            print(json.dumps({"without_grade": count}), file=sys.stderr)
            return UNGRADED
        note_inputs(questions, staged, record, grading)
        if not staged.exists():
            plan = sha256(FINAL)
            score_set(questions, made, pairs, staged, fresh, final_sha256=plan)
    if read_json(staged)["rankings_sha256"] != graded:
        raise Stop("the scorer made other rankings")
    sync(staged)
    record.note("scored", result_sha256=sha256(staged))
    publish(questions, staged, output, record)
    return 0


def publish(questions, staged, output, record):
    """Move the score to its place, if the journal has it and its grades."""
    if record.last("scoring")["grades_sha256"] != grade_hashes(questions):
        raise Stop("the set has other grades now than for the score")
    if staged.exists() and not output.exists():
        staged.replace(output)
        sync(output)
    known = record.last("scored")["result_sha256"]
    if not output.exists() or sha256(output) != known:
        raise Stop(f"{output.name} is gone, or isn't the one in the journal")


def advance(job, arms, pairs, questions, folder, *rest):
    """Rank the set in the first call, and score it in a later one."""
    made = encode_all(job, arms, questions, folder)
    _, record, _ = rest
    if record.last("ranked"):
        return score_ranked(questions, made, pairs, folder, *rest)
    rankings = folder / "rankings.jsonl"
    write_rankings(questions, made, rankings)
    sync(rankings)
    sync(folder)
    known = {"grades_sha256": grade_hashes(questions)}
    record.note("ranked", rankings_sha256=sha256(rankings), **known)
    print("the rankings are ready: grade, then start again", file=sys.stderr)
    return UNGRADED


def open_set(final, questions, output, record):
    """Refuse a second plan, and a result that the journal doesn't have.

    The test set also waits until the journals have all other results of the
    report. So a new home folder, which has no journal, can't open it again.
    """
    if questions.split == "test":
        if not record.alone:
            raise Stop("the test set was opened with another plan")
        load_results(final, output.parent, without=(output.name,))
    if output.exists() and not record.last("scored"):
        raise Stop(f"the journal doesn't have this {output.name}")


def run(job, output, grading=(), repaired=False):
    """Score one set as final.toml plans it, and only once.

    The first look at the test set fixes final.toml, the scorer and the output.
    """
    check_paths(job)
    private_directory(output.parent)
    commit = clean_commit()
    final = tomllib.loads(FINAL.read_text(encoding="utf-8"))
    this = {
        "final_sha256": sha256(FINAL),
        "scorer_sha256": scorer_sha256(),
        "output": str(output),
    }
    # Another final.toml is another run, with a folder of its own.
    folder = output.with_name(f"{output.stem}-{this['final_sha256'][:12]}")
    questions = QuestionSet(job["set"], REPO)
    arms, pairs = planned_run(final, questions, job, output)
    with journal(questions.identity) as (lines, write):
        record = Record(lines, write, commit, repaired, **this)
        open_set(final, questions, output, record)
        if record.last("scored"):
            publish(questions, folder / output.name, output, record)
        else:
            check_votes(questions, REPO / job["set"]["qrels"], grading)
            record.start()
            rest = folder, output, record, grading
            if code := advance(job, arms, pairs, questions, *rest):
                return code
        load_result(final, output)
        print(output.read_text(encoding="utf-8"), end="")
    return 0


def build(spec, site, *questions):
    lab = Finals(spec, site)
    with (lab.folder / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Only final.toml may reach the standard output.
        with contextlib.redirect_stdout(sys.stderr):
            lab.prepare()
            lab.collect(lab.make())
            lab.project()
    print(lab.final_toml(*questions))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser(
        "build", help="the keeper gives the SHA-256 of both question files"
    )
    make.add_argument("site", type=Path)
    make.add_argument("test_questions")
    make.add_argument("dev_questions")
    score = commands.add_parser("run")
    score.add_argument("job", type=Path)
    score.add_argument("output", type=Path)
    score.add_argument(
        "--repaired",
        action="store_true",
        help="go on after a decision, as docs/FINAL.md allows it",
    )
    score.add_argument(
        "--grading",
        nargs="+",
        type=Path,
        default=[],
        help="map.json of the pool and all answers of the judges",
    )
    args = parser.parse_args()
    try:
        if args.command == "run":
            # With other threads, two close results can swap their places.
            # This must stand before the first import of numpy.
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            job = tomllib.loads(args.job.read_text(encoding="utf-8"))
            output = args.output.absolute()
            return run(job, output, args.grading, args.repaired)
        spec = tomllib.loads(SPEC.read_text(encoding="utf-8"))
        site = tomllib.loads(args.site.read_text(encoding="utf-8"))
        build(spec, site, args.test_questions, args.dev_questions)
    except Stop as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
