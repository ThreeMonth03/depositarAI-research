"""Read the study's own files with a small invented catalog."""

import io
import os
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from embedding import (
    finals,
    holm,
    inputs,
    projection,
    report,
    score,
    search,
    train,
)
from embedding.artifacts import sha256
from tests.test_finals import write
from tests.test_keeper_programs import case, key_of
from tests.test_projection import ROWS

SECRET = "PRIVATE_TEXT"
IDS = list("abcdefghijk")
PROJECTION = "projection-0123456789ab"
PILOT = "s0-pilot-0-ebase"


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / "out"
        self.out.mkdir(mode=0o700)
        self.plan = self.root / "final.toml"
        for module in (holm, report):
            self.enterContext(patch.object(module, "FINAL", self.plan))
        self.enterContext(patch.dict(os.environ, HOME=str(self.root)))
        self.source = search.SPEC.read_text()
        self.spec = tomllib.loads(self.source)
        self.spec["splits"] = {
            k: v for k, v in self.spec["splits"].items() if v == "dev"
        }
        self.settings = self.root / "round2.toml"
        self.enterContext(patch.object(score, "SETTINGS", self.settings))
        self.enterContext(patch.object(search, "SPEC", self.settings))
        self.argv = [str(self.root), "--finals", str(self.out)]
        self.argv += ["--set", str(self.root / "job")]
        self.argv += ["--writers", str(self.root / "writers")]
        self.make_sets()
        self.make_runs()
        self.make_stages()
        self.make_test()

    def make_sets(self):
        datasets = [
            {"id": d, "title": SECRET, "chunks": [i]}
            for i, d in enumerate(IDS)
        ]
        datasets[1]["chunks"].append(len(IDS))
        write(
            self.root / "corpus",
            {"datasets": datasets, "unique_chunks": [*IDS, "more"]},
        )
        for d in datasets:
            d.update(project="other", notes="", tags=[], resources=[])
        datasets[1]["project"] = SECRET
        write(self.root / "metadata", datasets)
        self.configs = {}
        writers = {}
        for split, count in (("test", 41), ("validation", 3)):
            cases, grades, turns = [], [], {}
            for i in range(count):
                name = f"{SECRET}-{split}-{i}"
                key = key_of(name)
                target = "a" if i < 20 else "b"
                cases.append(
                    dict(case(name, SECRET, target), family_id=i // 2)
                )
                writers[key] = "Claude" if i < 15 else "Codex"
                scored = i < (30 if split == "test" else 1)
                for d in IDS:
                    if d == "k":
                        turns[key] = {"undecidable": [d]}
                    else:
                        grades.append(
                            f"{key} 0 {d} {int(scored and d == target)}"
                        )
            config = {
                "name": split,
                "corpus": "corpus",
                "metadata": "metadata",
            }
            for field, value in (
                ("questions", {"split": split, "cases": cases}),
                ("qrels", "\n".join(grades)),
                ("undecidable", {"turns": turns}),
            ):
                config[field] = f"{split}.{field}"
                write(self.root / config[field], value)
            self.configs[split] = config
            questions = inputs.load_questions(self.root / config["questions"])
            self.spec["splits"][inputs.question_hash(questions)] = split
        write(self.root / "writers", writers)
        settings = self.source.replace("[splits]", "[original]")
        write(
            self.settings,
            settings + search.toml_table("[splits]", self.spec["splits"]),
        )
        job = search.toml_table("[set]", self.configs["test"])
        job += search.toml_table("[validation]", self.configs["validation"])
        write(self.root / "job", job)

    def make_runs(self):
        site = {"folder": str(self.root), "remote": str(self.root)}
        with patch.object(search, "clean_commit", return_value="abc"):
            self.lab = search.Lab(self.spec, site, self.settings)
        settings = {**self.spec["fixed"], **self.spec["recipes"]["r01"]}
        for stage in (1, 2):
            for name in ("c2", *(f"r0{i}" for i in range(1, 7 - stage))):
                if (stage, name) == (1, "r01"):
                    continue
                fit = search.Run(stage, name, 1, "ours", 3, settings)
                self.lab.add(
                    fit.key, "1", "done", stage=stage, name=name, seed=1
                )

        with (
            patch.object(self.lab, "wait", side_effect=[(1, 0.25), (0, 1.5)]),
            patch.object(self.lab, "keep"),
            patch.object(self.lab, "finish"),
            redirect_stdout(io.StringIO()),
        ):
            fit = search.Run(1, "r01", 1, "stage1", 3, settings)
            row = self.lab.run(fit)
        folder = self.lab.vectors(row, 1)[0].parent
        folder.mkdir(mode=0o700)
        # Exercise the log writer without fitting or saving a model.
        encoder = Mock()
        encoder.model.parameters.return_value = [torch.zeros(1)]
        with (
            patch.object(train, "optimization", return_value=(None, None)),
            patch.object(train, "train_epoch", return_value=(0, [1, 2, 3])),
            patch.object(train, "checkpoint", return_value="toy"),
        ):
            train.fit(
                encoder, ROWS, folder, dict(settings, stop_epoch=1, seed=1), {}
            )
        settings = projection.recipe(self.spec, "r01")
        for rate in self.spec["baselines"]["projection"]["learning_rate"]:
            fit = search.Run(
                4,
                f"{PROJECTION}-{rate}",
                1,
                "ours",
                10,
                {**settings, "learning_rate": rate},
            )
            self.lab.add(
                fit.key,
                "1",
                "done",
                stage=4,
                name=fit.name,
                seed=1,
                data=fit.data,
                stop_epoch=10,
                **{k: fit.settings[k] for k in search.SETTINGS},
            )
        self.lab.add("r01 / 192-tokens", "1", "omitted: no time", stage=5)

    def produce(self, label, arms, pairs=(), split="validation", **options):
        questions = score.QuestionSet(self.configs[split], self.root)
        folder = self.out if split == "test" else self.root
        output = folder / f"{label}.json"
        rankings = folder / f"{label}.rankings.jsonl"
        if split == "test":
            rankings = (
                folder / f"test-{sha256(self.plan)[:12]}" / "rankings.jsonl"
            )
            rankings.parent.mkdir(mode=0o700, exist_ok=True)
            options["final_sha256"] = sha256(self.plan)
        planned = [
            {"name": name, "recipe": recipe, "seed": seed}
            for name, recipe, seed in arms
        ]

        # Only the encoder stands in. The scorer makes the fusion, the
        # counts, the comparisons, the hashes and both files.
        def rank(arm):
            name = arm["name"]
            rows = []
            for i, q in enumerate(questions.questions):
                (target,) = q["targets"]
                if split == "test":
                    hit = (
                        i >= 20 if name == "base-0" else arm["seed"] in (1, 2)
                    )
                else:
                    hit = (
                        name.startswith(("s1-r01-", "s2-r01-", "s3-r01-"))
                        and name.endswith("-e1")
                        if i == 0
                        else name.startswith(("s1-r02-", "s2-r02-"))
                    )
                rest = [d for d in IDS if d != target]
                rows.append([target, *rest] if hit else [*rest, target])
            return rows, {
                "weights_sha256": name,
                "format": "fp32",
                "vocabulary_sha256": "toy",
            }

        with patch.object(questions, "vector_rankings", rank):
            self.assertEqual(
                score.score_set(
                    questions, planned, pairs, output, rankings, **options
                ),
                0,
            )
        return output

    def stage(self, number, suffix="", rename=None, pairs=None):
        arms = [(PILOT, "base", 0)]
        if number < 3:
            names = ["c2", *(f"r0{i}" for i in range(1, 7 - number))]
            for recipe in names:
                for epoch in search.EPOCHS:
                    name = f"s{number}-{recipe}-1-e{epoch}"
                    arms.append((name, f"{recipe}-e{epoch}", 1))
            defaults = []
        else:
            for recipe in ("c2", "r01"):
                for seed in (1, 2, 3):
                    arms.append(
                        (
                            f"s2-{recipe}-1-e1"
                            if seed == 1
                            else f"s3-{recipe}-{seed}-e1",
                            recipe,
                            seed,
                        )
                    )
            defaults = [("c2", "r01"), ("base", "c2"), ("base", "r01")]
        if rename:
            arms = [(n, rename.get(n, r), s) for n, r, s in arms]
        return self.produce(
            f"stage-{number}{suffix}",
            arms,
            defaults if pairs is None else pairs,
        )

    def make_stages(self):
        for number in (1, 2, 3):
            self.stage(number)
        grades = self.root / self.configs["validation"]["qrels"]
        self.old_grades = grades.read_text()
        write(grades, self.old_grades.replace(" 0 a 0", " 0 a 1"))
        for number in (1, 2, 3):
            self.stage(number, "-final")
        arms = [(PILOT, "base", 0)]
        for rate in self.spec["baselines"]["projection"]["learning_rate"]:
            for epoch in range(1, 11):
                name = f"s4-{PROJECTION}-{rate}-1-e{epoch}"
                arms.append((name, f"{rate}-e{epoch}", 1))
        self.project = self.produce(PROJECTION, arms)

    def make_test(self):
        files = {
            **{
                name: sha256(self.root / name)
                for name in ("stage-1.json", "stage-2.json", "stage-3.json")
            },
            self.project.name: sha256(self.project),
        }
        arms = [("base-0", "base", 0)]
        arms += [(f"r01-{s}", "r01", s) for s in (1, 2, 3)]
        config = self.configs["test"]
        known = {
            name: sha256(self.root / config[name])
            for name in ("questions", "corpus", "metadata")
        }
        text = search.toml_table(
            "", {"settings_sha256": sha256(self.settings)}
        )
        text += search.toml_table("[test.sha256]", known)
        for name, recipe, seed in arms:
            arm = {"recipe": recipe, "seed": seed, "weights_sha256": name}
            arm |= {"format": "fp32", "vocabulary_sha256": "toy"}
            text += search.toml_table("[[test.arm]]", arm)
        text += search.toml_table("[search]", files)
        text += search.toml_table("[product]", {"recipe": "r01", "seed": 1})
        text += search.toml_table("[results]", {"test.json": "test"})
        text += search.toml_table(
            "[groups.primary]", {"test.json": [["base", "r01"]]}
        )
        write(self.plan, text)
        self.test = self.produce("test", arms, [("base", "r01")], "test")
        for identity, split in self.spec["splits"].items():
            if split not in ("dev", "validation", "test"):
                continue
            digest = sha256(self.plan) if split != "validation" else "0" * 64
            names = (
                ("dev.json", "dev-fp32.json")
                if split == "dev"
                else ("test.json",)
            )
            # The test scratch space can itself be inside a checkout.
            with (
                patch.object(
                    finals,
                    "private_directory",
                    return_value=self.root / finals.JOURNALS,
                ),
                finals.journal(identity) as (_, log),
            ):
                for name in names:
                    run = {
                        "output": str(self.root / SECRET / name),
                        "final_sha256": digest,
                        "commit": "abc",
                    }
                    for state in ("started", "ranked", "repaired", "scoring"):
                        log(state=state, **run)
                    result = sha256(self.test)
                    log(state="scored", result_sha256=result, **run)
            path = self.root / finals.JOURNALS / f"{identity}.jsonl"
            self.argv.extend(["--journal", str(path)])

    def output(self):
        with redirect_stdout(io.StringIO()) as text:
            report.main(self.argv)
        return text.getvalue()

    def test_tables(self):
        output = self.output()
        self.assertEqual(output.count("### "), 6)
        self.assertNotIn(SECRET, output)
        self.assertNotIn(str(self.root), output)
        for line in (
            "1 | 1 | r01 | 1 | failed | 0.25",
            "1 | 2 | r01 | 1 | done | 1.5",
            "5 | 1 | r01 / 192-tokens |  | omitted: no time",
            "test | bm25 |  | vector | 30",
            "test | r01-1 | 1 | vector | 30 | 1.0 | 1.0",
            "test | r01-3 | 3 | vector | 30 | 0.0 | 1.0",
            "test | bm25 | vector | 0 | 0",
            "test | bm25 | fused | 0 | 0",
            "test | base-0 | vector | 0 | 20",
            "test | base-0 | fused | 0 | 0",
            "test | r01-3 | vector | 0 | 41",
            "stage-1 | r01, r02, r03, r04 | r02, r01, r03, r04 | no",
            "stage-2 | r01 | r02 | yes",
            "stage-3 | r01 | c2 | yes",
            "dev | dev.json",
            "dev | dev-fp32.json",
            "validation | test.json",
            "test | test.json",
        ):
            self.assertIn(f"| {line} |", output)
        self.assertIn("| 3 | 8 |", output)
        self.assertIn("### Scores · 95% interval", output)
        for rate in (0.0001, 0.001, 0.01):
            self.assertIn(
                f"| projection | 1 | done | 0.0 | ours | 10 | {rate} |", output
            )
            for epoch in range(1, 11):
                arm = f"s4-{PROJECTION}-{rate}-1-e{epoch}"
                self.assertIn(f"| {PROJECTION} | {arm} | 1 | vector |", output)
        for name, n, families, mean in (
            ("Claude", 15, 8, 2 / 3),
            ("Codex", 15, 8, 0),
            ("One chunk", 20, 10, 2 / 3),
            ("Several chunks", 10, 5, -1 / 3),
            ("Without largest project", 20, 10, 2 / 3),
            ("Equal project weight", 30, 15, 1 / 6),
        ):
            row = output.split(f"| {name} |")[1].splitlines()[0]
            self.assertIn(f" {n} | {families} |", row)
            self.assertAlmostEqual(float(row.split("|")[-2]), mean)

    def test_small_groups(self):
        groups = {"Claude": [(1, 0)] * 9, "Codex": []}
        projects = {"A": [(1, 0)] * 10, "B": [(2, 1)] * 9}
        rows = list(report.group_rows(groups, projects, {"A": 10, "B": 9}))
        self.assertIn(("Without largest project", 9, 1, 1), rows)
        self.assertIn(("Claude", 9, 1, 0), rows)
        self.assertIn(("Codex", 0, 0, "—"), rows)

    def test_replay_uses_run_and_epoch(self):
        grades = self.root / self.configs["validation"]["qrels"]
        write(grades, self.old_grades)
        path = self.stage(2, "-final", {"s2-r01-1-e1": "r03-e1"})
        result = inputs.read_json(path)
        rows = {r["name"]: r for r in self.lab.rows() if r["stage"] == "2"}
        self.assertEqual(
            search.shortlist(self.spec, 2, rows, result["arms"])[0], ["r01"]
        )
        old = inputs.read_json(self.root / "stage-2.json")
        with self.assertRaises(search.Stop):
            search.replay(self.spec, 2, rows, old, result)
        with self.assertRaisesRegex(SystemExit, "invalid:"):
            self.output()

    def test_replay_rejects_other_comparisons(self):
        pairs = [("base", "c2"), ("c2", "r01"), ("base", "r01")]
        self.stage(3, "-final", pairs=pairs)
        with self.assertRaisesRegex(SystemExit, "invalid: Final grades"):
            self.output()

    def test_replay_checks_current_grades(self):
        grades = self.root / self.configs["validation"]["qrels"]
        current = grades.read_text()
        write(grades, self.old_grades)
        for number in (1, 2, 3):
            self.stage(number, "-final")
        write(grades, current)
        with self.assertRaisesRegex(SystemExit, "invalid: Final grades"):
            self.output()

    def test_replay_checks_undecided_file(self):
        file = self.root / self.configs["validation"]["undecidable"]
        write(file, file.read_text() + "\n")
        with self.assertRaisesRegex(SystemExit, "invalid: Final grades"):
            self.output()

    def test_projection_hash(self):
        self.produce(PROJECTION, [(PILOT, "base", 0)])
        with self.assertRaisesRegex(SystemExit, "invalid: .* score"):
            self.output()

    def test_a_score_that_no_journal_knows_is_refused(self):
        self.test.write_text(self.test.read_text() + "\n")
        with self.assertRaisesRegex(SystemExit, "invalid: test score"):
            self.output()

    def test_missing_scores_have_no_interval(self):
        self.test.unlink()
        for stage in ("stage-3", "stage-3-final"):
            (self.root / f"{stage}.json").unlink()
        self.assertNotIn("95% interval", self.output())

    def test_private(self):
        result = inputs.read_json(self.test)
        result["bm25"]["seed"] = SECRET
        self.assertEqual(next(report.scores("test", result))[2], "")
        with redirect_stderr(io.StringIO()) as error:
            with self.assertRaisesRegex(SystemExit, "^invalid arguments$"):
                report.main([str(self.root), "--unknown", SECRET])
        self.assertNotIn(SECRET, error.getvalue())
        for name, seed in (
            ("s1-r01-1X1-e1", 1.1),
            ("s1-r01-1-e1", True),
            (SECRET, 1),
        ):
            self.produce("stage-1", [(name, "r01-e1", seed)])
            with self.assertRaisesRegex(
                SystemExit, "^invalid: stage-1 score$"
            ):
                self.output()

    def test_an_input_that_was_not_given_leaves_its_table_out(self):
        for option, table in (
            ("--writers", "Test gain"),
            ("--set", "Final grades"),
        ):
            at = self.argv.index(option)
            del self.argv[at : at + 2]
            with self.subTest(option):
                self.assertIn(f"not available: {table}", self.output())

    def test_a_wrong_path_stops_before_the_first_table(self):
        wrong = str(self.root / SECRET)
        for option, label in (
            ("--journal", "--journal #4"),
            ("--set", "--set"),
            ("--writers", "--writers"),
            ("--finals", "--finals"),
        ):
            with (
                self.subTest(option),
                redirect_stdout(io.StringIO()) as text,
                self.assertRaisesRegex(SystemExit, f"^{label}: no such file$"),
            ):
                report.main([*self.argv, option, wrong])
            self.assertEqual(text.getvalue(), "")
