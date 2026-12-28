"""Check stage 4 without a GPU, from the checkpoints to the corrected values.

As in the rehearsal of the protocol, a copy of the repository has its own
round2.toml and final.toml.
"""

import contextlib
import fcntl
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from embedding import finals, holm, inputs, score, search
from embedding.artifacts import jsonl, sha256
from embedding.holm import correct
from embedding.inputs import (
    document_texts,
    full_question_hash,
    load_questions,
    payload,
    query_texts,
    question_hash,
)
from tests.finals_stand_in import make_vectors

STAND_IN = Path(__file__).with_name("finals_stand_in.py")
PYTHON = f"""#!/usr/bin/env bash
PYTHONPATH={search.REPO} exec {sys.executable} \
    {STAND_IN} "$@"
"""
CORPUS = {
    "datasets": [
        {"id": "a", "title": "Rain", "chunks": [0]},
        {"id": "b", "title": "Wind", "chunks": [1]},
        {"id": "c", "title": "Snow", "chunks": [2, 0]},
    ],
    "unique_chunks": ["rain data", "wind data", "snow data"],
}
GRADES = "{q}1/1 0 a 2\n{q}1/1 0 b 0\n{q}1/1 0 c 0\n{q}2/1 0 b 1\n"


def write(path, value, mode=0o600):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    text = value if isinstance(value, str) else json.dumps(value)
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)
    return path


class FinalTests(unittest.TestCase):
    """The training machine is another folder, reached through bash."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.repo = self.root / "repo"
        self.final = self.repo / "embedding" / "final.toml"
        self.calls = write(self.root / "calls", "")
        packages = self.root / "packages"
        (packages / "nvidia" / "cublas" / "lib").mkdir(parents=True)
        self.output = self.root / "out"
        for name in ("home", "lab", "gpu", "out", "models"):
            (self.root / name).mkdir(mode=0o700)
        for name in ("embedding", "scripts"):
            shutil.copytree(search.REPO / name, self.repo / name)
        write(self.root / "bin" / "nvidia-smi", "#!/usr/bin/env bash\n", 0o700)
        self.python = write(self.root / "python", PYTHON, 0o700)
        self.status = b""
        names = ("validation", "dev", "public", "test")
        self.sets = {name: self.write_set(name) for name in names}
        self.site = self.write_site()
        self.settings = self.register()
        for patch in (
            mock.patch.object(search, "git", self.git),
            mock.patch.object(search, "REPO", self.repo),
            mock.patch.object(inputs, "VALIDATION_SHA256", self.validation),
            mock.patch.object(finals, "SPEC", self.settings),
            mock.patch.object(score, "SETTINGS", self.settings),
            mock.patch.object(finals, "FINAL", self.final),
            mock.patch.object(holm, "FINAL", self.final),
            mock.patch.object(finals, "REPO", self.repo),
            mock.patch.object(finals, "NO_NETWORK", ()),
            mock.patch.dict(
                os.environ,
                PATH=f"{self.root / 'bin'}:{os.environ['PATH']}",
                HOME=str(self.root / "home"),
                CALLS=str(self.calls),
                CRASH=str(self.root / "crash"),
                PACKAGES=str(packages),
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.write_search()

    def git(self, *args):
        if args[0] == "archive":
            command = ["tar", "-c", "embedding", "scripts"]
            return subprocess.run(
                command,
                cwd=search.REPO,
                check=True,
                stdout=subprocess.PIPE,
            ).stdout
        return {"rev-parse": b"abc\n", "status": self.status}[args[0]]

    def write_set(self, name):
        """Write two questions with their grades and the catalog."""
        folder = self.root / name
        cases = [
            {
                "case_id": f"{name}{number}",
                "family_id": f"{name}{number}",
                "language": "en",
                "turns": [
                    {
                        "turn": 1,
                        "query": f"private {name} {text}",
                        "expected": {
                            "behavior": "search",
                            "datasets": [
                                {"dataset_id": key, "role": "anchor"}
                            ],
                        },
                    }
                ],
            }
            for number, text, key in ((1, "rain", "a"), (2, "wind", "b"))
        ]
        write(folder / "questions.json", {"split": name, "cases": cases})
        grades = GRADES.format(q=name)
        write(folder / "qrels.txt", grades)
        turns = {f"{name}2/1": {"undecidable": ["a", "c"]}}
        write(folder / "undecidable.json", {"turns": turns})
        write(folder / "corpus.json", CORPUS)
        write(folder / "metadata.json", [])
        texts = payload(document_texts(CORPUS)[0]).decode()
        write(folder / "documents.json", texts)
        questions = load_questions(folder / "questions.json")
        texts = payload(query_texts(questions)).decode()
        write(folder / "queries.json", texts)
        files = {
            **finals.PUBLIC_FILES,
            "undecidable": "undecidable.json",
        }
        return {
            "name": name,
            **{key: str(folder / file) for key, file in files.items()},
        }

    def write_site(self):
        """Write both models' folders, the archives and the private file."""
        for name in ("base", "similar", "larger"):
            write(self.root / name / "tokenizer.json", "tokenizer")
            write(self.root / name / "model.safetensors", name)
        for name in finals.OLDER:
            file = self.root / "models" / f"{name}-0" / "model.gguf"
            write(file, f"old {name}")
        tools = self.root / "tools"
        write(tools / "llama" / "llama-quantize", 'cp "$1" "$2"\n', 0o700)
        write(tools / "source" / "convert.py", "")
        rows = [
            {
                "query": f"about {title}",
                "document": self.document(title),
                "negatives": [self.document(other)],
                "known": [title],
            }
            for title, other in ((f"t{i}", f"t{69 - i}") for i in range(70))
        ]
        write(self.root / "ours.jsonl", "\n".join(map(json.dumps, rows)))
        for name in ("llama", "source"):
            command = ["tar", "-czf", f"{name}.tar.gz", name]
            subprocess.run(command, cwd=tools, check=True)
        return {
            "ssh": ["bash", "-c"],
            "remote": str(self.root / "gpu"),
            "remote_python": str(self.python),
            "base": str(self.root / "base"),
            "gpu_lock": str(self.root / "gpu.lock"),
            "cpus": str(min(os.sched_getaffinity(0))),
            "poll_seconds": 0.05,
            "folder": str(self.root / "lab"),
            "python": [str(self.python)],
            "local_base": str(self.root / "base"),
            "inputs": str(self.root / "validation"),
            "data": {"ours": str(self.root / "ours.jsonl")},
            "set": self.sets["validation"],
            "finals": {
                "models": str(self.root / "models"),
                "public": str(self.root / "public"),
                "similar": str(self.root / "similar"),
                "larger": str(self.root / "larger"),
                "converter": str(tools / "source.tar.gz"),
                "llama": str(tools / "llama.tar.gz"),
            },
        }

    @staticmethod
    def document(key):
        text = f"text of {key}"
        return {"id": key, "family": key, "title": key, "text": text}

    def register(self):
        """Put the hashes of the made-up files into the copy of round2.toml."""
        path = self.repo / "embedding" / "round2.toml"
        spec = tomllib.loads(path.read_text())
        splits = {name: key for key, name in spec["splits"].items()}
        baselines, export = spec["baselines"], spec["export"]
        models = self.root / "models"
        catalog = self.root / "validation"
        paths = {
            spec["sets"]["catalog_sha256"]: catalog / "corpus.json",
            spec["sets"]["metadata_sha256"]: catalog / "metadata.json",
            spec["sets"]["documents_sha256"]: catalog / "documents.json",
            baselines["base"]["q8_0_sha256"]: models / "base-0/model.gguf",
            baselines["c1"]["q8_0_sha256"]: models / "c1-0/model.gguf",
            export["converter_sha256"]: self.root / "tools/source.tar.gz",
            export["llama_cpp_sha256"]: self.root / "tools/llama.tar.gz",
            export["vocabulary_sha256"]: self.root / "base/tokenizer.json",
        }
        changes = {old: sha256(file) for old, file in paths.items()}
        for name, files in self.sets.items():
            questions = load_questions(Path(files["questions"]))
            changes[splits[name]] = question_hash(questions)
            if name == "validation":
                self.validation = full_question_hash(questions)
        changes["fit_seeds = [1, 2, 3]"] = "fit_seeds = [1, 2]"
        text = path.read_text()
        (ours,) = [x for x in text.splitlines() if x.startswith("ours = ")]
        known = sha256(self.root / "ours.jsonl")
        changes[ours] = f'ours = {{ pairs = 70, sha256 = "{known}" }}'
        for old, new in changes.items():
            self.assertIn(old, text)
            text = text.replace(old, new)
        path.write_text(text)
        # The scorer runs in the copy, with the fixture's validation hash.
        source = path.with_name("inputs.py")
        code = source.read_text()
        source.write_text(
            code.replace(inputs.VALIDATION_SHA256, self.validation)
        )
        return path

    def write_search(self):
        """Write what the search leaves behind: r03 stopped after epoch 1."""
        spec = tomllib.loads(self.settings.read_text())
        lab = search.Lab(spec, self.site, self.settings)
        runs = [(0, "pilot", 0), (2, "r01", 1), (2, "r03", 1), (2, "c2", 1)]
        runs += [(3, "r03", 2), (3, "c2", 2)]
        arms = {}
        for stage, name, seed in runs:
            stop = {"r03": 1, "c2": 2}.get(name, 3)
            values = {"stage": stage, "name": name, "seed": seed}
            values["stop_epoch"] = 3 if stage == 2 else stop
            key = f"s{stage}-{name}-{seed}"
            row = lab.add(key, "1", "done", **values)
            here = lab.folder / search.folder_name(row)
            here.mkdir(mode=0o700)
            weights = self.root / "base" / "model.safetensors"
            epoch = stop if stage else "base"
            if stage:
                there = self.root / "gpu" / here.name / "weights"
                weights = there / f"epoch-{epoch}.safetensors"
                write(weights, f"{name}-{seed}")
                arms[f"{key}-e{epoch}"] = {
                    "recipe": name,
                    "seed": seed,
                    "weights_sha256": sha256(weights),
                    # The first seed is the better one.
                    "vector": {"ndcg_at_10": {"mean": 1 / seed}},
                }
            for texts in ("documents", "queries"):
                make_vectors(
                    self.root / "validation" / f"{texts}.json",
                    weights,
                    self.root / "base" / "tokenizer.json",
                    here / f"{texts}-{epoch}.npy",
                    "fp32",
                    32,
                )
        files = score.set_files(self.site["set"], self.root)
        hashes = score.set_hashes(files, self.settings)
        head = {
            "descriptive": False,
            "scorer_sha256": score.scorer_sha256(self.settings.parent),
            "set": {"split": "validation", "sha256": hashes},
        }
        for name in ("stage-3", "stage-5"):
            ranks = lab.folder / f"{name}.rankings.jsonl"
            write(ranks, "rankings")
        head["rankings_sha256"] = sha256(ranks)
        lead = {"a": "c2", "b": "r03", "interval_95": [0.01, 1]}
        stage = {**head, "arms": arms, "comparisons": [lead]}
        for number in (1, 2, 3):
            write(lab.folder / f"stage-{number}.json", stage)
        pair = {**lead, "a": "r03", "b": "192-tokens"}
        ablation = {**pair, "n": 2, "families": 2, "delta": 0.1, "p": 0.01}
        shorter = {
            f"s5-192-tokens-{seed}-e1": {"recipe": "192-tokens", "seed": seed}
            for seed in (1, 2)
        }
        stage = {
            **head,
            "arms": {**arms, **shorter},
            "comparisons": [ablation],
        }
        for folder in (self.output, lab.folder):
            write(folder / "stage-5.json", stage)

    def main(self, *args):
        """Return the exit code and the output, or the error message."""
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["finals", *map(str, args)]),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = finals.main()
        return code, (err if code else out).getvalue()

    def build(self):
        site = {**self.site}
        nested = [(f"[{k}]", site.pop(k)) for k in ("set", "data", "finals")]
        tables = [("", site), *nested]
        text = "\n".join(search.toml_table(*table) for table in tables)
        path = write(self.root / "site.toml", text)
        files = [self.sets[name]["questions"] for name in ("test", "dev")]
        return self.main("build", path, *map(sha256, map(Path, files)))

    def score(self, name, output, *options, **changes):
        job = {
            "models": str(self.root / "models"),
            "python": [str(self.python)],
            "server": ["llama-server"],
        }
        encoders = {n: str(self.root / n) for n in ("base", *finals.OTHERS)}
        files = {**self.sets[name], **changes}
        tables = [("", job), ("[encoders]", encoders), ("[set]", files)]
        text = "\n".join(search.toml_table(*table) for table in tables)
        path = write(self.root / "job.toml", text)
        return self.main("run", path, self.output / output, *options)

    def test_from_the_checkpoints_to_the_corrected_values(self):
        (self.root / "crash").touch()
        code, text = self.build()
        self.assertEqual(code, 0)
        self.check_training_machine()
        # A finished job isn't repeated.
        calls = self.calls.read_text()
        self.assertEqual(self.build(), (0, text))
        self.assertEqual(self.calls.read_text(), calls)
        self.final.write_text(text)
        self.check_models(tomllib.loads(text))
        self.check_refusals()
        with self.assertRaisesRegex(FileNotFoundError, "dev.json"):
            self.score("test", "test.json")
        self.assertEqual(self.journal(), [])
        self.score_the_others()
        self.check_test_run()
        rows = list(correct(tomllib.loads(text), self.output))
        self.assertEqual(
            [(row["group"], row["tests"]) for row in rows],
            [("primary", 1)] + [("baselines", 11)] * 11 + [("ablations", 1)],
        )

    def score_the_others(self):
        """Rank all sets but the test set, and then score them."""
        others = (
            ("dev", "dev.json"),
            ("dev", "dev-fp32.json"),
            ("public", "public.json"),
        )
        for code in (3, 0):
            for name, output in others:
                self.assertEqual(self.score(name, output)[0], code, output)
                self.assertEqual((self.output / output).exists(), not code)

    def refuse(self, message, *options, output="test.json"):
        """The run stops before the scorer starts."""
        with mock.patch.object(finals, "score_set") as scorer:
            code, text = self.score("test", output, *options)
        scorer.assert_not_called()
        self.assertEqual(code, 2)
        self.assertIn(message, text)

    def start_test(self):
        """Go as far as the rankings of the test set."""
        self.final.write_text(self.build()[1])
        self.score_the_others()
        self.assertEqual(self.score("test", "test.json")[0], 3)
        (folder,) = self.output.glob("test-*")
        return folder / "rankings.jsonl"

    def test_a_second_call_scores_the_graded_rankings_and_nothing_else(self):
        rankings = self.start_test()
        self.check_changed_rankings(rankings)
        # A home folder without the journals can't open the set again.
        (self.root / "empty").mkdir(mode=0o700)
        with (
            mock.patch.dict(os.environ, HOME=str(self.root / "empty")),
            self.assertRaisesRegex(ValueError, "journals here don't have"),
        ):
            self.score("test", "test.json")
        self.check_missing_target()
        self.assertFalse((self.output / "test.json").exists())
        with mock.patch.object(finals, "clean_commit", return_value="new"):
            self.refuse("another commit")
            code, made = self.score("test", "test.json", "--repaired")
        self.assertEqual(code, 0)
        states = ["started", "ranked", *["started"] * 3, "repaired"]
        self.assertEqual(self.journal(), [*states, "scoring", "scored"])
        self.assertEqual(self.score("test", "test.json"), (0, made))

    def check_changed_rankings(self, path):
        """Neither another file nor another order gets a score."""
        graded = path.read_bytes()
        path.write_bytes(graded + b"\n")
        self.refuse("weren't graded")
        path.write_bytes(graded)
        with mock.patch.object(finals, "DEPTH", 1):
            self.refuse("weren't graded")
        self.assertEqual(path.read_bytes(), graded)
        self.assertFalse(any(file.is_dir() for file in path.parent.iterdir()))

    def check_missing_target(self):
        """The target of a question needs a grade, even if nobody finds it."""
        path = Path(self.sets["test"]["qrels"])
        grades = path.read_text()
        path.write_text(grades.replace("test1/1 0 a 2\n", ""))
        with mock.patch.object(finals, "score_set") as scorer:
            found = self.score("test", "test.json")
        scorer.assert_not_called()
        self.assertEqual(found, (3, '{"without_grade": 1}\n'))
        path.write_text(grades)

    def write_votes(self, grade=2):
        """Write grades.jsonl with this grade for the first pair."""
        votes = {("test1/1", "a"): grade, ("test1/1", "b"): 0}
        votes |= {("test1/1", "c"): 0, ("test2/1", "b"): 1}
        votes |= {("test2/1", "a"): None, ("test2/1", "c"): None}
        rows = [
            {"key": key, "dataset": name, "grade": vote, "all": [vote, vote]}
            for (key, name), vote in votes.items()
        ]
        text = "\n".join(map(json.dumps, rows))
        return write(self.root / "test" / "grades.jsonl", text)

    def end_while_scoring(self, scorer, *options):
        with (
            mock.patch.object(finals, "score_set", scorer),
            self.assertRaises(MemoryError),
        ):
            self.score("test", "test.json", *options)
        self.refuse("has no result: look at the end of the journal")

    def test_a_run_that_ended_while_it_scored_needs_a_decision(self):
        staged = self.start_test().with_name("test.json")
        write(staged, "a score that no journal knows")
        self.refuse("the journal has no start of the score")
        staged.unlink()
        self.end_while_scoring(mock.Mock(side_effect=MemoryError))
        self.assertFalse(staged.exists())
        # After a decision, the same files are scored, and no others.
        qrels = Path(self.sets["test"]["qrels"])
        grades = qrels.read_text()
        qrels.write_text(grades.replace("a 2", "a 1"))
        votes = self.write_votes(1)
        found = write(self.root / "map.json", "{}")
        self.refuse("had other files", "--repaired", "--grading", found)
        qrels.write_text(grades)
        votes.unlink()

        def score_and_end(*args, **options):
            score.score_set(*args, **options)
            raise MemoryError

        self.end_while_scoring(score_and_end, "--repaired")
        # This score is complete, so nothing is scored again.
        first = staged.read_text()
        staged.write_text(first.replace('_sha256": "', '_sha256": "0'))
        self.refuse("made other rankings", "--repaired")
        staged.write_text(first)
        with mock.patch.object(finals, "score_set") as scorer:
            found = self.score("test", "test.json", "--repaired")
        scorer.assert_not_called()
        self.assertEqual(found, (0, first))
        self.check_saved_score(staged, first)

    def test_only_the_grades_that_the_votes_give_are_scored(self):
        self.start_test()
        found = write(self.root / "map.json", "{}")
        self.refuse("aren't those of grades.jsonl", "--grading", found)
        qrels, votes = Path(self.sets["test"]["qrels"]), self.write_votes()
        grades = qrels.read_text()
        qrels.write_text(grades.replace("a 2", "a 1"))
        self.refuse("aren't those of grades.jsonl", "--grading", found)
        self.assertNotIn("scoring", self.journal())
        qrels.write_text(grades)
        code, made = self.score("test", "test.json", "--grading", found)
        self.assertEqual(code, 0)
        # The score belongs to these grades, also when it is only printed.
        qrels.write_text(grades.replace("a 2", "a 1"))
        self.refuse("the set has other grades now")
        qrels.write_text(grades)
        votes.unlink()
        self.assertEqual(self.score("test", "test.json"), (0, made))

    def check_saved_score(self, staged, made):
        """Only the score with the hash in the journal counts."""
        result = self.output / "test.json"
        # The run ended before the score got its place.
        result.rename(staged)
        with mock.patch.object(finals, "score_set") as scorer:
            self.assertEqual(self.score("test", "test.json"), (0, made))
        scorer.assert_not_called()
        other = made.replace("}", "} ", 1)
        result.write_text(other)
        self.refuse("isn't the one in the journal")
        # The run ended before the last line of the journal.
        self.assertEqual(self.journal()[-2:], ["scoring", "scored"])
        lines = self.record.read_text().splitlines(keepends=True)
        self.record.write_text("".join(lines[:-1]))
        self.refuse("the journal doesn't have this test.json")

    def test_a_file_is_on_the_disk_before_the_journal_names_it(self):
        fsync, order = os.fsync, []

        def note(descriptor):
            order.append(os.fstat(descriptor).st_ino)
            fsync(descriptor)

        self.final.write_text(self.build()[1])
        with mock.patch.object(os, "fsync", note):
            self.assertEqual(self.score("dev", "dev.json")[0], 3)
        journals = self.root / "home" / finals.JOURNALS
        (journal,) = journals.iterdir()
        (folder,) = self.output.glob("dev-*")
        first = [journal, journals, journals, journals.parent, journal]
        # The file is also there before it gets its name.
        rankings = folder / "rankings.jsonl"
        files = [rankings, rankings, folder, folder, self.output]
        expected = [path.stat().st_ino for path in (*first, *files, journal)]
        self.assertEqual(order, expected)

    def test_tied_seeds_follow_the_registered_order(self):
        path = self.root / "lab" / "stage-3.json"
        stage = json.loads(path.read_text())
        # The second value is less than the tolerance below the first.
        for seed, mean in ((1, 0.1 + 0.2), (2, 0.3)):
            arm = stage["arms"][f"s{seed + 1}-r03-{seed}-e1"]
            arm["vector"]["ndcg_at_10"]["mean"] = mean
        stage["arms"] = dict(reversed(stage["arms"].items()))
        path.write_text(json.dumps(stage))
        spec = tomllib.loads(self.settings.read_text())
        self.assertEqual(finals.Finals(spec, self.site).median_seed, 1)

    def test_no_seed_is_missing_or_there_twice(self):
        path = self.root / "lab" / "stage-5.json"
        stage = json.loads(path.read_text())
        gone = stage["arms"].pop("s5-192-tokens-2-e1")
        for arms in ({}, {"x": {**gone, "seed": 1}}, {"x": gone, "y": gone}):
            changed = {**stage, "arms": {**stage["arms"], **arms}}
            path.write_text(json.dumps(changed))
            code, message = self.build()
            self.assertEqual(code, 2)
            self.assertIn("stage-5.json needs each seed", message)
        path.write_text((self.output / "stage-5.json").read_text())
        plan = tomllib.loads(self.build()[1])
        plan["test"]["arm"] = [
            arm for arm in plan["test"]["arm"] if arm["seed"] != 2
        ]
        questions = score.QuestionSet(self.sets["dev"], self.root)
        with self.assertRaisesRegex(search.Stop, "dev.json needs each seed"):
            finals.planned_run(plan, questions, {}, self.output / "dev.json")

    def test_only_the_files_of_the_same_input_are_used_again(self):
        self.assertEqual(self.build()[0], 0)
        first = self.calls.read_text()
        public = self.root / "public" / "documents.json"
        texts = public.read_text()
        public.write_text(texts.replace("rain", "hail"))
        # Without its vectors, a receipt is worth nothing.
        (remote,) = (self.root / "gpu").glob("s4-finals-*")
        (remote / "c1-0" / "documents.npy").unlink()
        # A damaged copy on this host is replaced.
        model = self.root / "models" / "c2-1" / "model.gguf"
        model.write_text("damaged")
        self.assertEqual(self.build()[0], 0)
        self.assertNotEqual(model.read_text(), "damaged")
        more = self.calls.read_text().removeprefix(first)
        self.assertEqual(more.count("embedding.export"), 2)
        self.assertEqual(more.count("documents.json"), 4)
        self.assertEqual(more.count("public.json"), 3)
        self.assertNotIn("embedding.encode", more)
        # The older job still has its own files.
        public.write_text(texts)
        self.assertEqual(self.build()[0], 0)
        self.assertEqual(self.calls.read_text(), first + more)

    def test_a_projection_gets_a_second_attempt_and_no_third(self):
        crash = mock.Mock(side_effect=MemoryError)
        with mock.patch.object(finals.projection, "train", crash):
            for _ in range(2):
                with self.assertRaises(MemoryError):
                    self.build()
            self.assertIn("failed twice", self.build()[1])
        self.assertEqual(crash.call_count, 2)

    def test_stage_3_must_have_used_the_validation_set(self):
        path = self.root / "lab" / "stage-3.json"
        path.write_text(path.read_text().replace("validation", "dev"))
        code, message = self.build()
        self.assertEqual((code, message.split()[0]), (2, "stage-3.json"))
        self.site["set"] = self.sets["dev"]
        self.assertIn("registered validation questions", self.build()[1])

    def check_training_machine(self):
        """It makes each file once, and sees no question."""
        lines = self.calls.read_text().splitlines()
        # The first one crashed.
        self.assertEqual(sum("embedding.export" in x for x in lines), 5)
        self.assertEqual(sum("embedding.retrieve gpu" in x for x in lines), 9)
        self.assertEqual(sum("embedding.encode" in x for x in lines), 4)
        self.assertIn("--device cuda --limit 384", self.calls.read_text())
        for path in (self.root / "gpu").rglob("*"):
            if path.is_file() and "code-abc" not in path.parts:
                self.assertNotIn(b"private", path.read_bytes())

    def check_models(self, final):
        """An 8-bit model names the checkpoint that it was made from."""
        arms = {(a["recipe"], a["seed"]): a for a in final["test"]["arm"]}
        names = {("base", 0), ("c1", 0)}
        names |= {(name, seed) for name in ("c2", "r03") for seed in (1, 2)}
        self.assertEqual(set(arms), names)
        self.assertEqual(final["product"], {"recipe": "r03", "seed": 2})
        full = {
            (arm["recipe"], arm["seed"]): arm["weights_sha256"]
            for arm in final["dev-fp32"]["arm"]
        }
        others = {("similar", 0), ("larger", 0), ("base", 0)}
        others.add(("projection", 0))
        self.assertEqual(set(full), others | {("r03", 1), ("r03", 2)})
        for name in ("stage-1.json", "stage-2.json", "stage-3.json"):
            chosen = sha256(self.root / "lab" / name)
            self.assertEqual(final["search"][name], chosen)
        self.check_projection(final["search"], full["projection", 0])
        for seed in (1, 2):
            arm = arms["r03", seed]
            self.assertEqual(arm["checkpoint_sha256"], full["r03", seed])
            model = self.root / "models" / f"r03-{seed}" / "model.gguf"
            self.assertEqual(arm["weights_sha256"], sha256(model))
            name = tomllib.loads(self.settings.read_text())["export"]["name"]
            self.assertEqual(model.read_text(), f"r03-{seed} {name}")

    def check_projection(self, scores, chosen):
        """Validation chooses among all epochs of all rates."""
        (name,) = (key for key in scores if key.startswith("projection"))
        self.assertEqual(scores[name], sha256(self.root / "lab" / name))
        arms = json.loads((self.root / "lab" / name).read_text())["arms"]
        quality = {
            arm["weights_sha256"]: arm["vector"]["ndcg_at_10"]["mean"]
            for arm in arms.values()
        }
        # The score has the base, too.
        self.assertEqual(len(quality), 1 + 3 * 10)
        self.assertEqual(quality[chosen], max(list(quality.values())[1:]))

    def check_refusals(self):
        """A wrong file is found before a question is encoded."""
        calls = self.calls.read_text()
        other = str(write(self.root / "other.json", {**CORPUS, "date": 1}))
        empty = str(write(self.root / "empty.json", [{"id": "none"}]))
        model = self.root / "models" / "r03-2" / "model.gguf"
        for name, output, changes, message in (
            ("dev", "test.json", {}, "isn't planned"),
            ("test", "dev.json", {}, "isn't planned"),
            ("dev", "other.json", {}, "isn't planned"),
            ("dev", "dev.json", {"corpus": other}, "corpus isn't the file"),
            ("test", "test.json", {"metadata": empty}, "metadata isn't"),
            ("dev", "dev.json", {"qrels": "qrels.txt"}, "absolute path"),
        ):
            with self.subTest(message=message):
                code, text = self.score(name, output, **changes)
                self.assertEqual(code, 2)
                self.assertIn(message, text)
        path = Path(self.sets["dev"]["questions"])
        questions, made = path.read_text(), model.read_text()
        path.write_text(questions.replace('_id": "dev2", "l', '_id": "x", "l'))
        self.assertIn("questions isn't", self.score("dev", "dev.json")[1])
        path.write_text(questions)
        model.write_text("another")
        self.assertIn("r03-2 isn't", self.score("dev", "dev.json")[1])
        model.write_text(made)
        self.status = b" M embedding/final.toml"
        self.assertIn("commit", self.score("dev", "dev.json")[1])
        self.status = b""
        self.assertEqual(self.calls.read_text(), calls)

    def journal(self):
        """List what the journal of the test set says."""
        questions = load_questions(Path(self.sets["test"]["questions"]))
        folder = self.root / "home" / finals.JOURNALS
        self.record = folder / f"{question_hash(questions)}.jsonl"
        return [line["state"] for line in jsonl(self.record)]

    def score_alone(self, *args, **options):
        """Score, while a second call has to wait for the journal."""
        with self.record.open() as other, self.assertRaises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return score.score_set(*args, **options)

    def check_test_run(self):
        """The rankings come first, then the grades, then the only score."""
        names = ("qrels", "undecidable")
        files = {name: Path(self.sets["test"][name]) for name in names}
        graded = {name: path.read_text() for name, path in files.items()}
        files["qrels"].write_text("")
        files["undecidable"].write_text('{"turns": {}}')
        final = sha256(self.final)
        folder = self.output / f"test-{final[:12]}"
        folder.symlink_to(self.root / "models")
        with self.assertRaisesRegex(ValueError, "non-symlink"):
            self.score("test", "test.json")
        folder.unlink()
        self.assertEqual(self.score("test", "test.json")[0], 3)
        self.assertTrue((folder / "rankings.jsonl").exists())
        for name, path in files.items():
            path.write_text(graded[name])
        # From here on, no other plan and no other place for the result.
        calls, text = self.calls.read_text(), self.final.read_text()
        self.final.write_text(f"{text}\n")
        self.refuse("another plan")
        self.final.write_text(text)
        (self.output / "a").mkdir(mode=0o700)
        self.refuse("another plan", output="a/test.json")
        # The journal gets the hashes of the grades and of all behind them.
        self.refuse("--grading must name their files")
        behind = write(self.root / "map.json", "{}")
        self.write_votes()
        with mock.patch.object(finals, "score_set", self.score_alone):
            code, made = self.score("test", "test.json", "--grading", behind)
        self.assertEqual((code, json.loads(made)["final_sha256"]), (0, final))
        states = ["started", "started", "ranked", "started", "started"]
        self.assertEqual(self.journal(), [*states, "scoring", "scored"])
        *_, inputs_, scored = jsonl(self.record)
        self.assertEqual(
            (inputs_["grades_sha256"], inputs_["grading_sha256"]),
            (
                {name: sha256(path) for name, path in files.items()},
                {str(behind): sha256(behind)},
            ),
        )
        result = self.output / "test.json"
        self.assertEqual(scored["result_sha256"], sha256(result))
        self.assertEqual(self.score("test", "test.json"), (0, made))
        self.assertEqual(self.calls.read_text(), calls)
        result.rename(self.root / "away")
        self.refuse("is gone")
        (self.root / "away").rename(result)


if __name__ == "__main__":
    unittest.main()
