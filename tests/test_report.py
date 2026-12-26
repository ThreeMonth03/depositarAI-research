"""Check all six tables with invented inputs."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from embedding import holm, report, score, search
from embedding.artifacts import sha256
from tests.test_keeper_programs import case, key_of

SECRET = "PRIVATE_TEXT"
METRIC = "ndcg_at_10"


class ReportTests(unittest.TestCase):
    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value))
        path.chmod(0o600)
        return path

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        plan = 'product.recipe = "r01"\nsearch = {}\n'
        plan += 'results."test.json" = "test"\n'
        plan += 'groups.primary."test.json" = [["base", "r01"]]'
        self.plan = self.write("final.toml", plan)
        for module in (holm, report):
            self.enterContext(patch.object(module, "FINAL", self.plan))
        self.digest = sha256(self.plan)
        self.argv = [str(self.root), "--set", str(self.root / "job")]
        self.argv += ["--writers", str(self.root / "writers")]
        self.make_test()
        self.make_stages()
        self.make_runs()

    def make_test(self):
        # Twenty gains of 2/3 and ten of -1/3. Each family has two turns.
        cases, grades, ranks, writers = [], [], [], {}
        ids = [f"d{i}" for i in range(11)]
        datasets = [{"id": d, "title": SECRET, "chunks": [0]} for d in ids]
        datasets[1]["chunks"].append(1)
        corpus = {"datasets": datasets, "unique_chunks": ["a", "b"]}
        self.write("corpus", corpus)
        for d in datasets:
            d.update(project="other", notes="", tags=[], resources=[])
        datasets[1]["project"] = SECRET
        self.write("metadata", datasets)
        for i in range(30):
            key = key_of(f"{SECRET}{i}")
            target = ids[int(i >= 20)]
            row = case(key[:-2], SECRET, target)
            cases.append(dict(row, family_id=i // 2))
            writers[key] = "Claude" if i < 15 else "Codex"
            grades.append(f"{key} 0 {target} 1")
            rest = [d for d in ids if d != target]
            hit, miss = [target, *rest], [*rest, target]
            systems = {"r01-1": hit, "r01-2": hit, "r01-3": miss}
            systems["base-0"] = miss if i < 20 else hit
            ranks.append(json.dumps({"key": key, "ranks": systems}))
        self.write("writers", writers)
        self.write("questions", {"split": "dev", "cases": cases})
        self.write("qrels", "\n".join(grades))
        names = ("corpus", "metadata", "questions", "qrels")
        files = {n: self.root / n for n in names}
        config = {n: n for n in names} | {"name": "test"}
        self.write("job", search.toml_table("[set]", config))
        path = Path(f"test-{self.digest[:12]}") / "rankings.jsonl"
        ranking = self.write(path, "\n".join(ranks))
        arms = {"base-0": self.arm("base", 0, 1 / 3)}
        for seed, value in enumerate((1, 1, 0), 1):
            arms[f"r01-{seed}"] = self.arm("r01", seed, value)
        result = self.result(arms, [self.lead("base", 1 / 3)])
        hashes = score.set_hashes(files, search.SPEC)
        result["set"] = {"split": "test", "sha256": hashes}
        result["final_sha256"] = self.digest
        result["rankings_sha256"] = sha256(ranking)
        self.write("test.json", result)
        spec = report.tomllib.loads(search.SPEC.read_text())
        for digest, split in spec["splits"].items():
            if split not in ("validation", "test"):
                continue
            plan = self.digest if split == "test" else "0" * 64
            event = {"time": "2026-01-01T00:00:00+00:00", "output": SECRET}
            event["final_sha256"] = plan
            states = ("started", "scored")
            lines = [json.dumps(dict(event, state=v)) for v in states]
            path = self.write(digest + ".jsonl", "\n".join(lines))
            self.argv.extend(["--journal", str(path)])

    def arm(self, recipe, seed, value):
        def summary(mean):
            return {"n": 30, "mean": mean}

        vector = {METRIC: summary(value), "recall_at_20": summary(1)}
        fused = {METRIC: summary(0.5), "recall_at_20": summary(0.75)}
        arm = {"recipe": recipe, "seed": seed, "vector": vector}
        return dict(arm, fused=fused, decided={METRIC: summary(value)})

    def lead(self, base, delta):
        def values(value, low, high):
            return {"n": 30, "delta": value, "interval_95": [low, high]}

        lead = {"a": base, "b": "r01", **values(delta, 0.1, 0.6)}
        lead["fused"] = values(0, -0.2, 0.2)
        lead["decided"] = values(0.25, 0.1, 0.5)
        return lead

    def result(self, arms, pairs):
        keyword = self.arm("bm25", 0, 0.5)
        del keyword["seed"]
        result = {"arms": arms, "bm25": keyword, "comparisons": pairs}
        result.update(descriptive=False, scorer_sha256=score.scorer_sha256())
        return dict(result, ungraded_top10=0, undecidable_top10=7)

    def make_stages(self):
        for stage in (1, 2, 3):
            for suffix in ("", "-final"):
                arms, pairs = {}, []
                if stage < 3:
                    for i in range(1, 6 if stage == 1 else 5):
                        name = f"r0{i}"
                        value = 1 / i
                        if suffix and i == (5 if stage == 1 else 2):
                            value = 1.1
                        key = f"s{stage}-{name}-1-e1"
                        arms[key] = self.arm(name + "-e1", 1, value)
                else:
                    for name in ("c2", "r01"):
                        for seed in (1, 2, 3):
                            key = f"s3-{name}-{seed}-e1"
                            arms[key] = self.arm(name, seed, 0.5)
                    pairs.append(self.lead("c2", 0.25))
                result = self.result(arms, pairs)
                result["rankings_sha256"] = str(stage)
                result["set"] = {"sha256": {"qrels": suffix}}
                self.write(f"stage-{stage}{suffix}.json", result)

    def make_runs(self):
        runs = """stage,run,name,seed,commit,attempt,status
1,s1-r01-1,r01,1,abc,1,failed
1,s1-r01-1,r01,1,abc,2,done
1,s1-r01-1,r01,1,abc,3,started
5,r01 / 192-tokens,,,,1,omitted: no time
"""
        self.write("runs.csv", runs)
        log = '{"negatives":8}\n{"epoch":1,"step_seconds":[1,2,3]}'
        self.write("s1-r01-1-a2-abc/training-run.jsonl", log)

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
            "1 | 1 | r01 | 1 | failed | unknown | unknown",
            "1 | 2 | r01 | 1 | done | 3 | 8",
            "1 | 3 | r01 | 1 | started | unknown | unknown",
            "5 | 1 | r01 / 192-tokens |  | omitted: no time"
            " | unknown | unknown",
            "test | r01-1 | 1 | vector | 30 | 1 | 1",
            "test | r01-2 | 2 | fused | 30 | 0.5 | 0.75",
            "test | r01-3 | 3 | vector | 30 | 0 | 1",
            f"test | r01 over base |  | vector | 30 | {1 / 3} |  | 0.1 | 0.6",
            "test | r01 over base |  | fused | 30 | 0 |  | -0.2 | 0.2",
            "test | r01 over base |  | decided | 30 | 0.25 |  | 0.1 | 0.5",
            "test | 0 | 7",
            "stage-1 | r01, r02, r03, r04 | r05, r01, r02, r03 | yes",
            "stage-2 | r01 | r02 | yes",
            "stage-3 | r01 | r01 | no",
        ):
            self.assertIn(f"| {line} |", output)
        for state in ("started", "scored"):
            time = "2026-01-01T00:00:00+00:00"
            self.assertIn(f"validation | {time} | {state} | rehearsal", output)
            self.assertIn(f"test | {time} | {state} | opening", output)
        for name, n, families, mean in (
            ("Claude", 15, 8, 2 / 3),
            ("Codex", 15, 8, 0),
            ("One chunk", 20, 10, 2 / 3),
            ("Several chunks", 10, 5, -1 / 3),
            ("Without largest project", 10, 5, -1 / 3),
            ("Equal project weight", 30, 15, 1 / 6),
        ):
            row = output.split(f"| {name} |")[1].splitlines()[0]
            self.assertIn(f" {n} | {families} |", row)
            self.assertAlmostEqual(float(row.split("|")[-2]), mean)

    def test_missing(self):
        (self.root / "writers").unlink()
        self.assertIn("not available: Test gain", self.output())

    def test_omissions(self):
        groups = {"Claude": [(1, 0)] * 9}
        projects = {i: [(i, 1)] * 4 for i in range(4)}
        rows = list(report.group_rows(groups, projects))
        self.assertIn(("Without largest project", 12, 3, 1), rows)
        self.assertIn(("Equal project weight", 16, 4, 1), rows)
        self.assertEqual(rows[-1], ("Under 10 questions: Claude",))

    def test_private(self):
        path = self.root / "test.json"
        self.write(path, path.read_text().replace("r01-1", SECRET))
        with self.assertRaisesRegex(SystemExit, "^invalid: test score$"):
            self.output()
