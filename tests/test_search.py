"""Check the recipe search without a GPU: its rules, then a small full run."""

import contextlib
import gzip
import io
import json
import os
import subprocess
import tempfile
import tomllib
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from embedding import inputs, score, search
from embedding.artifacts import sha256
from embedding.bm25 import BM25
from embedding.metrics import TIE_TOLERANCE, fuse
from embedding.train import load_recipe

STAND_IN = '''#!/usr/bin/env -S python3 -I -S
"""Stand in for training, encoding and scoring. Logs each fit."""
import hashlib, json, os, sys, tomllib
from pathlib import Path

module, args = sys.argv[3], sys.argv[4:]
if module == "embedding.train":
    config = tomllib.loads(Path(args[4]).read_text())["training"]
    attempt = Path.cwd().name.removesuffix("-abc")
    with open(os.environ["FITS"], "a") as log:
        print(attempt, file=log)
    if attempt in os.environ.get("CRASH", "").split():
        sys.exit(1)
    for epoch in range(1, config["stop_epoch"] + 1):
        Path(args[2], f"epoch-{epoch}.safetensors").write_text(
            json.dumps({**config, "epoch": epoch})
        )
    Path(args[2], "training-run.jsonl").write_text(
        '{"pairs": 3000, "negatives": 2000}\\n'
        + '{"step_seconds": [1, 1, 34]}\\n' * config["stop_epoch"]
    )
elif module == "embedding.encode":
    if ("queries" in args[0]) != (args[-1] == "cpu"):
        sys.exit("questions are encoded here, documents on the GPU")
    Path(args[3]).write_text(Path(args[1]).read_text())
    Path(args[3]).with_suffix(".receipt.jsonl").write_text("{}")
elif module == "embedding.score":
    job = tomllib.loads(Path(args[0]).read_text())
    rankings = Path(args[args.index("--rankings") + 1])
    if not rankings.exists():
        rankings.write_text("open results")
        sys.exit(3)
    arms, groups = {}, {}
    for arm in job["arm"]:
        made = json.loads(Path(arm["queries"]).read_text())
        value = 0.5
        if made:
            value += 1000 * made["learning_rate"] - made["epoch"] / 1000
        groups.setdefault(arm["recipe"], []).append(value)
        arms[arm["name"]] = {
            "recipe": arm["recipe"],
            "seed": arm["seed"],
            "vector": {"ndcg_at_10": {"n": 1, "mean": value}},
            "fused": {"ndcg_at_10": {"n": 1, "mean": value}},
            "undecidable_top10": 4,
        }
    comparisons = [
        {"a": a, "b": b, "delta": 0, "interval_95": [0.01, 1],
         "seeds": [len(groups[a]), len(groups[b])]}
        for a, b in job["set"]["comparisons"]
    ]
    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    files = ("questions", "qrels", "undecidable")
    hashes = {key: digest(job["set"][key]) for key in files}
    hashes["settings"] = os.environ["SETTINGS_HASH"]
    head = {
        "descriptive": False,
        "scorer_sha256": os.environ["SCORER_HASH"],
        "rankings_sha256": digest(rankings),
        "set": {"split": job["set"]["name"], "sha256": hashes},
    }
    Path(args[1]).write_text(
        json.dumps({**head, "arms": arms, "comparisons": comparisons})
    )
'''


class DrawTests(unittest.TestCase):
    def setUp(self):
        self.spec = tomllib.loads(search.SPEC.read_text(encoding="utf-8"))

    def test_protocol_states_the_tie_and_thread_rules(self):
        path = search.REPO / "docs" / "PROTOCOL.md"
        text = " ".join(path.read_text(encoding="utf-8").split())
        rules = text.split("**Ties:**")[1].split("The test set is scored")[0]
        self.assertIn(f"tolerance of {TIE_TOLERANCE:g}", rules)
        self.assertIn("recipe order in `embedding/round2.toml`", rules)
        self.assertIn("Only the search and the final run fix", rules)
        self.assertIn("Local scoring inherits the thread settings", rules)
        note = text.split("| 2026-12-26 |")[-1]
        self.assertIn("No recipe of the second round had a score.", note)

    def test_registered_recipes_come_from_the_registered_seed(self):
        drawn = search.draw(
            self.spec["search"]["recipe_seed"], self.spec["space"]
        )
        recipes = dict(self.spec["recipes"])
        del recipes[search.REFERENCE]
        self.assertEqual(drawn, recipes)

    def test_each_value_is_drawn_equally_often(self):
        drawn = search.draw(1, self.spec["space"]).values()
        for key, times in (("temperature", {4}), ("batch_size", {8})):
            values = [recipe[key] for recipe in drawn]
            self.assertEqual({values.count(v) for v in values}, times)

    def test_subset_keeps_the_share_of_each_group(self):
        groups = ["taiwan"] * 60 + ["japan"] * 30 + ["world"] * 10

        def document(name, family):
            return {"id": name, "family": family, "text": name}

        # Every fourth row has a negative of the family of its document.
        rows = [
            {
                "id": i,
                "source": s,
                "language": "xx",
                "query": f"query {i}",
                "document": document(f"right {i}", f"family {i}"),
                "known": [f"right {i}"],
                "negatives": [
                    document(f"wrong {i}", f"family {i if i % 4 == 1 else -i}")
                ]
                * (i % 2),
            }
            for i, s in enumerate(groups)
        ]
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder, "all.jsonl")
            source.write_text("".join(f"{json.dumps(r)}\n" for r in rows))
            one, two = Path(folder, "1.jsonl"), Path(folder, "2.jsonl")
            first = search.subset(source, 20, 26, one)
            self.assertEqual(first, search.subset(source, 20, 26, two))
            part = list(map(json.loads, one.read_text().splitlines()))
            search.subset(source, 10, 26, two, with_negative=True)
            kept = list(map(json.loads, two.read_text().splitlines()))
            with self.assertRaisesRegex(ValueError, "only 25 rows"):
                search.subset(source, 26, 26, two, with_negative=True)
        self.assertEqual(
            Counter(row["source"] for row in part),
            {"taiwan": 12, "japan": 6, "world": 2},
        )
        ids = [row["id"] for row in part]
        self.assertEqual(ids, sorted(set(ids)))
        self.assertEqual({row["id"] % 4 for row in kept}, {3})


class TableLab(search.Lab):
    """Keep the table and the budget, but invent the result of each run."""

    def __init__(
        self, spec, folder, score, crashes=(), lead=0.01, crash_hours=0.1
    ):
        self.spec, self.folder = spec, Path(folder)
        self.table = self.folder / "runs.csv"
        self.commit = self.spec_sha256 = "fixed"
        self.score_of, self.crashes, self.lead = score, crashes, lead
        self.crash_hours = crash_hours
        self.runs, self.compared, self.kept = {}, {}, {}

    def wait(self, run, row):
        self.runs[run.key] = run
        if f"{run.key}-a{row['attempt']}" in self.crashes:
            return 1, self.crash_hours
        return 0, search.expected_hours(self.spec, run)

    def time_ratio(self, run, row):
        return ""

    def encode_questions(self, row, epoch):
        pass

    def keep(self, row, epoch):
        self.kept[row["run"]] = epoch

    def score(self, name, arms, pairs=()):
        self.compared[name] = [*pairs]
        return {
            "arms": {
                f"{row['run']}-e{epoch}": {
                    "recipe": recipe,
                    "seed": int(row["seed"]),
                    "vector": {
                        "ndcg_at_10": {
                            "mean": self.score_of(self.runs[row["run"]], epoch)
                        }
                    },
                }
                for row, epoch, recipe in arms
            },
            "comparisons": [
                {
                    "a": a,
                    "b": b,
                    "interval_95": None
                    if self.lead is None
                    else [self.lead, 1],
                }
                for a, b in pairs
            ],
        }


def likes_high_rates(run, epoch):
    return 0.5 + 1000 * run.settings["learning_rate"] - epoch / 1000


class RuleTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.spec = tomllib.loads(search.SPEC.read_text(encoding="utf-8"))
        self.spec["cost"] = {
            "hours_per_1000_documents": 0.041,
            "hours_per_encoding": 0.25,
        }
        sizes = {
            "ours": 15000,
            "people": 4870,
            "ours_cut": 8090,
            "arm_r": 8090,
        }
        for name, pairs in sizes.items():
            self.spec["data"][name]["pairs"] = pairs

    def search(self, **options):
        with contextlib.redirect_stdout(io.StringIO()):
            lab = TableLab(self.spec, self.folder, likes_high_rates, **options)
            return search.search(self.spec, lab), lab

    def stages(self, lab):
        return Counter(row["stage"] for row in lab.rows())

    def test_stages_follow_the_protocol(self):
        self.spec["budget"]["hours"] = 1000
        final, lab = self.search()
        self.assertEqual(final, "r03")
        self.assertEqual(self.stages(lab), {"1": 17, "2": 5, "3": 4, "5": 15})
        kept = {run: epoch for run, epoch in lab.kept.items() if epoch}
        final = {f"s2-{name}-1": 1 for name in ("c2", "r03")}
        final |= {f"s3-{n}-{s}": 1 for n in ("c2", "r03") for s in (2, 3)}
        self.assertEqual(kept, final)
        later = [row for row in lab.rows() if row["stage"] in ("3", "5")]
        self.assertEqual({row["stop_epoch"] for row in later}, {"1"})
        self.assertEqual(
            lab.compared,
            {
                "stage-1": [],
                "stage-2": [],
                "stage-3": [("c2", "r03"), ("base", "c2"), ("base", "r03")],
                "stage-5": [
                    ("arm-r", "ours-cut"),
                    ("r03", "other-negatives"),
                    ("r03", "people-only"),
                    ("r03", "192-tokens"),
                ],
            },
        )

    def test_a_tie_follows_the_table_of_recipes_and_the_earlier_epoch(self):
        with mock.patch(f"{__name__}.likes_high_rates", lambda *_: 0.5):
            final, lab = self.search()
        self.assertEqual(final, "r01")
        full = [row for row in lab.rows() if row["stage"] == "2"]
        names = ["c2", "r01", "r02", "r03", "r04"]
        self.assertEqual([row["name"] for row in full], names)
        later = [row for row in lab.rows() if row["stage"] == "3"]
        self.assertEqual({row["stop_epoch"] for row in later}, {"1"})

    def test_stage_two_ties_ignore_the_order_from_stage_one(self):
        def score(run, epoch):
            return 0.9 if run.stage == 1 and run.name == "r02" else 0.5

        with mock.patch(f"{__name__}.likes_high_rates", score):
            final, lab = self.search()
        full = [row["name"] for row in lab.rows() if row["stage"] == "2"]
        self.assertEqual(full[:3], ["c2", "r02", "r01"])
        self.assertEqual(final, "r01")

    def test_small_differences_in_means_and_intervals(self):
        def score(run, epoch):
            return 0.5 + 4e-16 * (int(run.name == "r02") + epoch)

        with mock.patch(f"{__name__}.likes_high_rates", score):
            final, lab = self.search(lead=4e-16)
        self.assertEqual(final, "c2")
        self.assertEqual(lab.compared["stage-3"][0], ("c2", "r01"))
        self.assertEqual(lab.kept["s2-r01-1"], 1)

    def test_no_measurable_question_keeps_c2(self):
        with mock.patch(f"{__name__}.likes_high_rates", lambda *_: None):
            final, lab = self.search(lead=None)
        self.assertEqual(final, "c2")
        self.assertEqual(lab.kept["s2-c2-1"], 1)

    def test_reference_stays_without_a_clear_lead(self):
        self.assertEqual(self.search(lead=-0.001)[0], search.REFERENCE)

    def test_stage_3_decides_with_both_recipes_and_all_seeds(self):
        arms = {
            f"{name}-{seed}": {"recipe": name, "seed": seed}
            for name in ("c2", "r03")
            for seed in (1, 2, 3)
        }
        lead = {"a": "c2", "b": "r03", "interval_95": [0.01, 1]}
        result = {"arms": arms, "comparisons": [lead]}
        self.assertEqual(search.decide(result, (1, 2, 3)), "r03")
        lead["interval_95"] = None
        self.assertEqual(search.decide(result, (1, 2, 3)), "c2")
        for changed in (
            {"arms": {k: v for k, v in arms.items() if k != "c2-3"}},
            {"comparisons": [{**lead, "a": "base"}]},
        ):
            with self.assertRaisesRegex(search.Stop, "all seeds"):
                search.decide({**result, **changed}, (1, 2, 3))

    def test_two_crashes_remove_a_recipe_and_one_does_not(self):
        final, lab = self.search(
            crashes=("s1-r03-1-a1", "s1-r03-1-a2", "s1-r10-1-a1")
        )
        self.assertEqual(final, "r10")
        self.assertNotIn("s2-r03-1", [row["run"] for row in lab.rows()])

    def test_the_search_needs_the_reference(self):
        with self.assertRaisesRegex(search.Stop, "failed twice"):
            self.search(crashes=("s1-c2-1-a1", "s1-c2-1-a2"))

    def test_budget_leaves_out_the_last_ablations(self):
        self.spec["budget"]["hours"] = 90
        _, lab = self.search(crashes=("s1-r05-1-a1",), crash_hours=18)
        status = {row["run"]: row["status"] for row in lab.rows()}
        self.assertEqual(status["s5-arm-r-1"], "done")
        self.assertEqual(status["r03 / 192-tokens"], "omitted: no time")
        self.assertNotIn("s5-192-tokens-1", status)
        hours = sum(float(row["hours"]) for row in lab.rows())
        self.assertLessEqual(hours, 90 - self.spec["budget"]["reserve"])

    def test_an_ablation_needs_all_its_seeds(self):
        self.spec["budget"]["hours"] = 1000
        _, lab = self.search(crashes=("s5-ours-cut-2-a1", "s5-ours-cut-2-a2"))
        status = {row["run"]: row["status"] for row in lab.rows()}
        self.assertEqual(status["arm-r / ours-cut"], "failed: seed missing")
        self.assertNotIn("s5-ours-cut-3", status)
        self.assertEqual(
            [pair for pair in lab.compared["stage-5"] if "arm-r" in pair], []
        )
        self.assertEqual(len(lab.compared["stage-5"]), 3)

    def test_budget_never_shortens_the_search(self):
        self.spec["budget"]["hours"] = 60
        with self.assertRaisesRegex(search.Stop, "stages 1 to 3 may not fit"):
            self.search()
        self.assertFalse((self.folder / "runs.csv").exists())

    def test_a_crash_can_use_up_the_time_for_its_second_attempt(self):
        with self.assertRaisesRegex(search.Stop, "s1-c2-1 is over the budget"):
            self.search(crashes=("s1-c2-1-a1",), crash_hours=1000)

    def test_data_ablation_gives_both_sides_one_negative(self):
        self.spec["recipes"]["r03"]["negatives"] = 2
        groups = dict(search.ablations(self.spec, "r03", 1))
        runs = groups["arm-r", "ours-cut"]
        self.assertEqual({run.settings["negatives"] for run in runs}, {1})
        self.assertEqual({run.data for run in runs}, {"arm_r", "ours_cut"})
        runs = groups["r03", "other-negatives"]
        self.assertEqual({run.settings["negatives"] for run in runs}, {0})

    def test_the_trainer_accepts_every_planned_fit(self):
        _, lab = self.search()
        file = self.folder / "recipe.toml"
        for run in lab.runs.values():
            file.write_text(search.recipe(self.spec, run))
            self.assertEqual(load_recipe(file)["stop_epoch"], run.stop_epoch)

    def test_the_scorer_accepts_the_settings(self):
        record = {"title": "rain", "notes": "", "tags": [], "resources": []}
        index = BM25([{"id": "a", **record}], self.spec["bm25"])
        self.assertEqual(index.matches("rain"), ["a"])
        self.assertEqual(
            fuse((["a"], ["b", "a"]), **self.spec["fusion"]), ["a", "b"]
        )
        self.assertEqual(
            sorted(self.spec["splits"].values()),
            ["dev", "public", "test", "validation"],
        )

    def test_judge_guide_is_the_registered_one(self):
        grading = self.spec["grading"]
        self.assertEqual(
            sha256(search.REPO / grading["guide"]), grading["guide_sha256"]
        )

    def test_the_scoring_code_is_the_registered_one(self):
        """With other code, the scores of the search wouldn't count any more.

        The protocol says what a change needs before the test set is opened.
        """
        protocol = search.REPO / "docs" / "PROTOCOL.md"
        self.assertIn(score.scorer_sha256(), protocol.read_text())

    def test_settings_are_complete_and_stay_fixed(self):
        lab = TableLab(self.spec, self.folder, likes_high_rates)
        file = self.folder / "round2.toml"
        questions = self.folder / "questions.json"
        questions.write_text('{"split": "validation", "cases": []}')
        questions.chmod(0o600)
        lab.site = {
            "set": {"corpus": file, "metadata": file, "questions": questions}
        }
        file.write_text('hours = "TODO dev"\n')
        with self.assertRaisesRegex(search.Stop, "open settings"):
            search.check(file, lab)
        file.write_text("hours = 1\n")
        for table, values, message in (
            ("recipes", {"r16": {}}, "drawn ones"),
            ("recipes", {"r17": {}}, "drawn ones"),
            ("fixed", {"query_tokens": 48}, "fixed setting"),
        ):
            changed = {**self.spec[table], **values}
            with (
                mock.patch.dict(lab.spec, {table: changed}),
                self.assertRaisesRegex(search.Stop, message),
            ):
                search.check(file, lab)
        with self.assertRaisesRegex(search.Stop, "corpus isn't"):
            search.check(file, lab)
        lab.spec["sets"] = dict.fromkeys(
            ("catalog_sha256", "metadata_sha256"), sha256(file)
        )
        with self.assertRaisesRegex(search.Stop, "validation questions"):
            search.check(file, lab)
        lab.spec["splits"] = {search.question_hash([]): "validation"}
        with self.assertRaisesRegex(search.Stop, "a family, .* was changed"):
            search.check(file, lab)
        known = search.full_question_hash([])
        change = mock.patch.object(inputs, "VALIDATION_SHA256", known)
        self.enterContext(change)
        search.check(file, lab)
        lab.spec_sha256 = "older"
        lab.add("s1-c2-1", "1", "done", stage=1)
        lab.spec_sha256 = "newer"
        with self.assertRaisesRegex(search.Stop, "changed"):
            search.check(file, lab)


class FullRunTests(unittest.TestCase):
    """The training machine is another folder, reached through bash."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name in ("lab", "gpu", "base", "inputs"):
            (self.root / name).mkdir(mode=0o700)
        command = self.root / "python"
        command.write_text(STAND_IN)
        command.chmod(0o700)
        # A free card: no process is listed.
        card = self.root / "bin" / "nvidia-smi"
        card.parent.mkdir()
        card.write_text("#!/usr/bin/env bash\n")
        card.chmod(0o700)
        (self.root / "base" / "model.safetensors").write_text("{}")
        for name in ("queries.json", "documents.json"):
            (self.root / "inputs" / name).write_text(name)
        spec = tomllib.loads(search.SPEC.read_text(encoding="utf-8"))
        spec["cost"] = {
            "hours_per_1000_documents": 0.01,
            "hours_per_encoding": 0.1,
        }
        spec["search"].update(fit_seeds=[1, 2], keep=1)
        spec["recipes"] = {
            name: spec["recipes"][name] for name in ("c2", "r01", "r03")
        }
        data = {}
        for name, part in spec["data"].items():
            data[name] = str(self.root / f"{name}.jsonl")
            Path(data[name]).write_text(name)
            part.update(pairs=1000, sha256=sha256(Path(data[name])))
        text = self.root / "inputs" / "documents.json"
        spec["sets"]["documents_sha256"] = sha256(text)
        grades = self.root / "grades.txt"
        grades.write_text("q/1 0 private-a 2\n")
        grades.chmod(0o600)
        unclear = self.root / "unclear.json"
        turns = {"q/1": {"undecidable": ["private-c"]}}
        unclear.write_text(json.dumps({"turns": turns}))
        unclear.chmod(0o600)
        (self.root / "private-questions").write_text("{}")
        self.spec, self.grades, self.unclear = spec, grades, unclear
        self.site = {
            "ssh": ["bash", "-c"],
            "remote": str(self.root / "gpu"),
            "remote_python": str(command),
            "base": str(self.root / "base"),
            "gpu_lock": str(self.root / "gpu.lock"),
            "cpus": str(min(os.sched_getaffinity(0))),
            "poll_seconds": 0.05,
            "folder": str(self.root / "lab"),
            "python": [str(command)],
            "local_base": str(self.root / "base"),
            "inputs": str(self.root / "inputs"),
            "data": data,
            "set": {
                "name": "validation",
                "questions": str(self.root / "private-questions"),
                "qrels": str(grades),
                "undecidable": str(unclear),
            },
        }
        code = subprocess.run(
            ["tar", "-c", "embedding", "scripts"],
            cwd=search.REPO,
            check=True,
            stdout=subprocess.PIPE,
        ).stdout
        self.answers = {
            "rev-parse": b"abc\n",
            "status": b"",
            "archive": code,
        }
        for patch in (
            mock.patch.object(search, "git", self.git),
            mock.patch.dict(
                os.environ,
                PATH=f"{card.parent}:{os.environ['PATH']}",
                FITS=str(self.root / "fits"),
                SETTINGS_HASH=sha256(search.SPEC),
                SCORER_HASH=score.scorer_sha256(),
                CRASH="s0-pilot-0-a1 s1-r01-1-a1",
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def start(self):
        with contextlib.redirect_stdout(io.StringIO()):
            lab = search.Lab(self.spec, self.site)
            lab.prepare()
            search.pilot(self.spec, lab)
            return search.search(self.spec, lab), lab.rows()

    def test_no_fit_starts_without_the_registered_files(self):
        for path in ("inputs", str(self.root / "a b")):
            self.site["inputs"] = path
            with self.assertRaisesRegex(search.Stop, "inputs isn't an abs"):
                self.start()
        self.site["inputs"] = str(self.root / "inputs")
        for table, key in (("data", "ours"), ("sets", "documents_sha256")):
            wrong = {"sha256": "TODO"} if table == "data" else "TODO"
            with (
                mock.patch.dict(self.spec[table], {key: wrong}),
                self.assertRaisesRegex(search.Stop, "registered file"),
            ):
                self.start()
        self.assertFalse((self.root / "fits").exists())

    def test_new_grades_before_each_stage_keep_the_earlier_scores(self):
        self.grades.write_text("")
        self.unclear.write_text('{"turns": {}}')
        scores, skipped = {}, []
        for stage in (1, 2, 3, 5):
            name = f"stage-{stage}"
            with self.assertRaisesRegex(search.Stop, f"grade .*{name}"):
                self.start()
            with self.grades.open("a") as stream:
                print(f"q/1 0 item-{stage} 1", file=stream)
            skipped.append(f"skip-{stage}")
            turns = {"q/1": {"undecidable": skipped}}
            self.unclear.write_text(json.dumps({"turns": turns}))
            scores[stage] = score.set_hashes(
                score.set_files(self.site["set"], self.root), search.SPEC
            )
        final, rows = self.start()
        self.assertEqual(final, "r03")
        for stage, hashes in scores.items():
            path = self.root / "lab" / f"stage-{stage}.json"
            saved = json.loads(path.read_text())["set"]["sha256"]
            self.assertEqual(saved, hashes)
            asked = tomllib.loads(path.with_suffix(".toml").read_text())["set"]
            for key in ("qrels", "undecidable"):
                copy = path.with_suffix(f".{key}")
                self.assertEqual(asked[key], str(copy))
                self.assertEqual(sha256(copy), hashes[key])
                self.assertEqual(copy.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.start(), (final, rows))

    def test_crash_lost_fit_missing_grades_and_restart(self):
        lost = self.root / "gpu" / "s1-c2-1-a1-abc"
        lost.mkdir()
        # The power cut came before the time was on the disk.
        (lost / "start").touch()
        (lost / "fit.log").write_text("power cut\n")
        with (
            mock.patch.object(search.Lab, "encode_questions", self.disk_full),
            self.assertRaises(OSError),
        ):
            self.start()
        with self.assertRaisesRegex(search.Stop, "grade .*stage-1"):
            self.start()
        vectors = self.root / "lab" / "s1-r03-1-a1-abc" / "documents-2.npy"
        vectors.rename(self.root / "away")
        with self.assertRaisesRegex(search.Stop, "s1-r03-1 are missing"):
            self.start()
        (self.root / "away").rename(vectors)
        with self.assertRaisesRegex(search.Stop, "grade .*stage-2"):
            self.start()
        for stage in (3, 5):
            with self.assertRaisesRegex(search.Stop, f"grade .*stage-{stage}"):
                self.start()
        decided = self.root / "lab" / "stage-3.json"
        made = decided.read_text()
        decided.write_text(made.replace("validation", "dev"))
        with self.assertRaisesRegex(search.Stop, "stage-3.json isn't a score"):
            self.start()
        decided.write_text(made)
        final, rows = self.start()
        self.assertEqual(final, "r03")
        self.assertEqual(
            [row["run"] for row in rows if row["status"] == "failed"],
            ["s0-pilot-0", "s1-c2-1", "s1-r01-1"],
        )
        # One fit for each row, except for the one that was lost.
        fits = (self.root / "fits").read_text().split()
        self.assertEqual(len(fits), len(rows) - 1)
        self.assertEqual(len(set(fits)), len(fits))
        self.assertEqual(self.start(), (final, rows))
        self.check_table(rows)
        self.check_privacy()
        self.check_weights(final)

    def git(self, *args):
        return self.answers[args[0]]

    def disk_full(self, *_):
        raise OSError("disk full")

    def test_a_fit_of_an_older_commit_does_not_count(self):
        with self.assertRaisesRegex(search.Stop, "grade .*stage-1"):
            self.start()
        fits = (self.root / "fits").read_text().split()
        (self.root / "lab").rename(self.root / "old-lab")
        (self.root / "lab").mkdir(mode=0o700)
        self.answers["rev-parse"] = b"def\n"
        with self.assertRaisesRegex(search.Stop, "grade .*stage-1"):
            self.start()
        again = (self.root / "fits").read_text().split()[len(fits) :]
        # CRASH names only attempts of the first commit.
        runs = ("s0-pilot-0", "s1-c2-1", "s1-r01-1", "s1-r03-1")
        self.assertEqual(again, [f"{run}-a1-def" for run in runs])

    def scored_stage(self):
        with self.assertRaisesRegex(search.Stop, "grade .*stage-1"):
            self.start()
        with self.assertRaisesRegex(search.Stop, "grade .*stage-2"):
            self.start()
        return search.Lab(self.spec, self.site)

    def test_a_finished_judgment_cannot_change_or_disappear(self):
        lab = self.scored_stage()
        graded = self.grades.read_text()
        unclear = self.unclear.read_text()
        empty = '{"turns": {}}'
        for grades, undecided, reason in (
            (graded.replace("a 2", "a 1"), unclear, "qrels"),
            ("", unclear, "qrels"),
            (graded, empty, "undecidable"),
            (graded + "q/1 0 private-c 0\n", empty, "undecidable"),
            ("", unclear.replace("private-c", "private-a"), "qrels"),
            (graded + "q/1 0 private-c 0\n", unclear, "both"),
            (graded * 2, unclear, "repeated"),
            ("bad row", unclear, "invalid"),
        ):
            self.grades.write_text(grades)
            self.unclear.write_text(undecided)
            with self.assertRaisesRegex(search.Stop, reason):
                lab.result("stage-1")
        self.grades.write_text(graded.replace(" 0 ", "   0  "))
        self.unclear.write_text(unclear + "\n")
        lab.result("stage-1")
        self.grades.unlink()
        with self.assertRaisesRegex(search.Stop, "missing"):
            lab.result("stage-1")

    def test_an_old_score_needs_the_original_grade_files_once(self):
        lab = self.scored_stage()
        name = "stage-1"
        result = lab.result(name)
        copies = [
            lab.folder / f"{name}.{key}" for key in ("qrels", "undecidable")
        ]
        for path in copies:
            path.unlink()
        for path in (self.grades, self.unclear):
            original = path.read_text()
            path.write_text(original + "\n")
            with self.assertRaisesRegex(search.Stop, "Restore .*stage-1"):
                lab.result(name)
            self.assertFalse(any(copy.exists() for copy in copies))
            path.write_text(original)
        self.assertEqual(lab.result(name), result)
        # A stop between the two files leaves one of them.
        copies[1].unlink()
        self.assertEqual(lab.result(name), result)
        self.assertTrue(all(copy.exists() for copy in copies))
        self.grades.write_text(self.grades.read_text() + "q/1 0 new 0\n")
        self.assertEqual(lab.result(name), result)
        copies[0].unlink()
        with self.assertRaisesRegex(search.Stop, "Restore .*stage-1"):
            lab.result(name)

    def test_a_compressed_file_of_undecided_results_stays_readable(self):
        packed = self.unclear.with_suffix(".json.gz")
        packed.write_bytes(gzip.compress(self.unclear.read_bytes()))
        packed.chmod(0o600)
        self.site["set"]["undecidable"] = str(packed)
        lab = self.scored_stage()
        lab.result("stage-1")
        copy = lab.folder / "stage-1.undecidable.gz"
        self.assertEqual(copy.read_bytes(), packed.read_bytes())

    def test_restart_refuses_a_score_with_other_inputs_or_scorer(self):
        lab = self.scored_stage()
        name = "stage-1"
        result = lab.result(name)
        with mock.patch.object(search, "scorer_sha256", return_value="new"):
            with self.assertRaisesRegex(search.Stop, "scorer"):
                lab.result(name)
        score = lab.folder / f"{name}.json"
        ranks = lab.folder / f"{name}.rankings.jsonl"
        questions = Path(self.site["set"]["questions"])
        for path, reason in (
            (score, "scorer"),
            (questions, "questions"),
            (lab.folder / f"{name}.qrels", "qrels"),
            (lab.folder / f"{name}.undecidable", "undecidable"),
            (ranks, "rankings"),
        ):
            original = path.read_bytes()
            if path == score:
                old = dict(result)
                old.pop("scorer_sha256", None)
                path.write_text(json.dumps(old))
            else:
                path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(search.Stop, reason):
                lab.result(name)
            path.write_bytes(original)
        self.assertEqual(lab.result(name), result)

    def test_a_new_commit_keeps_the_finished_stages(self):
        with self.assertRaisesRegex(search.Stop, "grade .*stage-1"):
            self.start()
        first = (self.root / "fits").read_text().split()
        self.answers["rev-parse"] = b"def\n"
        with self.assertRaisesRegex(search.Stop, "grade .*stage-2"):
            self.start()
        fits = (self.root / "fits").read_text().split()
        self.assertEqual(fits[: len(first)], first)
        self.assertEqual(
            fits[len(first) :], ["s2-c2-1-a1-def", "s2-r03-1-a1-def"]
        )

    def check_table(self, rows):
        """Each finished fit has scores for the epochs that were encoded."""
        for row in rows:
            scored = [e for e in search.EPOCHS if row[f"vector_{e}"]]
            expected = {"1": [1, 2, 3], "2": [1, 2, 3], "3": [1], "5": [1]}
            if row["status"] == "failed" or row["stage"] == "0":
                expected = {}
            self.assertEqual(scored, expected.get(row["stage"], []))

    def check_privacy(self):
        """No question and no grade may reach the training machine."""
        sent = [p for p in (self.root / "gpu").rglob("*") if p.is_file()]
        self.assertFalse([p for p in sent if "queries" in p.name])
        for path in sent:
            if "code-abc" not in path.parts:
                self.assertNotIn(b"queries", path.read_bytes())
                self.assertNotIn(b"private", path.read_bytes())

    def check_weights(self, winner):
        """Only the finalists stay, each at its stopping epoch."""
        kept = {
            f"{path.parents[1].name} {path.stem}"
            for path in (self.root / "gpu").rglob("weights/*.safetensors")
        }
        final = {f"s2-{name}-1-a1-abc" for name in ("c2", winner)}
        more = self.spec["search"]["fit_seeds"][1:]
        final |= {f"s3-{n}-{s}-a1-abc" for n in ("c2", winner) for s in more}
        self.assertEqual(kept, {f"{name} epoch-1" for name in final})
        self.assertFalse(list((self.root / "gpu").rglob("documents-*.npy")))
        self.assertFalse(list((self.root / "lab").rglob("*.safetensors")))


if __name__ == "__main__":
    unittest.main()
