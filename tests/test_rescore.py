"""Score made-up stages of a search a second time."""

import contextlib
import io
import json
import shutil
import tomllib
import unittest

from embedding import rescore, score
from embedding.artifacts import sha256
from embedding.search import toml_table
from tests import test_score


class RescoreTests(unittest.TestCase):
    def setUp(self):
        """Score three stages with the models of the test of the scorer."""
        fixture = test_score.ProgramTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.run_score()
        self.root = fixture.folder
        self.lab, self.output = self.root / "lab", self.root / "again"
        for folder in (self.lab, self.output):
            folder.mkdir(mode=0o700)
        config = tomllib.loads((self.root / "arms.toml").read_text())
        for name in rescore.STAGES:
            files = {
                key: str(self.root / value)
                for key, value in config["set"].items()
                if key not in ("name", "comparisons")
            }
            for key in rescore.GRADES:
                copy = str(self.lab / f"{name}.{key}")
                shutil.copy(files[key], copy)
                # The search made the copies of stage 1 after its score.
                if name != "stage-1":
                    files[key] = copy
            tables = [("[set]", {**config["set"], **files})]
            for arm in config["arm"]:
                paths = ("documents", "queries")
                arm = arm | {key: str(self.root / arm[key]) for key in paths}
                tables.append(("[[arm]]", arm))
            text = "\n".join(toml_table(*table) for table in tables)
            path = self.lab / f"{name}.toml"
            path.write_text(text)
            ranks = self.lab / f"{name}.rankings.jsonl"
            output = self.lab / f"{name}.json"
            score.main([str(path), str(output), "--rankings", str(ranks)])

    def files(self):
        return {path.name: path.read_bytes() for path in self.lab.iterdir()}

    def check(self):
        """Return the exit code and the values that differ in each score."""
        before, text = self.files(), io.StringIO()
        with contextlib.redirect_stdout(text):
            code = rescore.main(["check", str(self.lab), str(self.output)])
        self.assertEqual(self.files(), before)
        self.lines = list(map(json.loads, text.getvalue().splitlines()))
        self.assertEqual(len(self.lines), 3)
        return code, [line["different"] for line in self.lines]

    def change(self, name, change):
        path = self.lab / name
        result = json.loads(path.read_text())
        change(result)
        path.write_text(json.dumps(result))

    def test_the_same_scorer_gives_the_same_values(self):
        self.assertEqual(self.check(), (0, [{}] * 3))
        self.assertGreater(self.lines[0]["values"], 100)
        # Another scorer may have made the old score, if all values agree.
        self.change("stage-1.json", lambda x: x.update(scorer_sha256="old"))
        self.assertEqual(self.check(), (0, [{}] * 3))
        self.assertEqual(
            self.lines[0]["scorers"], ["old", score.scorer_sha256()]
        )

    def test_a_different_value_is_named(self):
        def change(result):
            del result["bm25"]["ungraded_skipped"]
            # Here, the new score has the value null.
            del result["final_sha256"]
            result["comparisons"][0]["interval_95"][1] = 7

        self.change("stage-2.json", change)
        code, (_, found, _) = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(
            {place: old for place, (old, _) in found.items()},
            {
                "bm25.ungraded_skipped": "absent",
                "comparisons.0.interval_95.1": 7,
                "final_sha256": "absent",
            },
        )

    def test_the_grades_of_a_stage_stay_its_own(self):
        """The first grades of the set have changed, but not the copies."""
        (self.root / "grades.qrels").write_text("")
        self.assertEqual(self.check()[0], 0)

    def test_final_grades_give_a_second_score(self):
        grades = (self.root / "grades.qrels").read_text()
        final = self.root / "final.qrels"
        final.write_text(grades.replace("q1/1 0 c 0", "q1/1 0 c 2"))
        final.chmod(0o600)
        job = self.root / "job.toml"
        names = {"qrels": final.name, "undecidable": "undecidable.json"}
        job.write_text(toml_table("[validation]", names))
        before = self.files()
        self.assertEqual(rescore.main(["final", str(self.lab), str(job)]), 0)
        after = self.files()
        self.assertEqual(before, {name: after[name] for name in before})
        for name in rescore.STAGES:
            old, new = (
                json.loads(after[f"{name}{end}.json"])
                for end in ("", "-final")
            )
            self.assertEqual(new["set"]["sha256"]["qrels"], sha256(final))
            self.assertEqual(new["rankings_sha256"], old["rankings_sha256"])
            self.assertNotEqual(new["arms"], old["arms"])
        self.change("stage-3.json", lambda x: x.update(rankings_sha256="0"))
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            code = rescore.main(["final", str(self.lab), str(job)])
        self.assertEqual(code, 1)
        self.assertIn("stage-3 has other rankings", errors.getvalue())

    def test_an_empty_folder_is_no_success(self):
        with self.assertRaisesRegex(SystemExit, "no score"):
            rescore.main(["check", str(self.output), str(self.output)])


if __name__ == "__main__":
    unittest.main()
