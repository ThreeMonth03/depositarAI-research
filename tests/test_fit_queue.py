"""Check the queue of fits against a stand-in for the training machine."""

import contextlib
import csv
import hashlib
import io
import json
import os
import subprocess
import time
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from embedding import fit_queue, search
from embedding.artifacts import sha256
from tests import test_search

LIST = Path(search.__file__).with_name("queue-stage-1.toml")
FITS = [f"s1-{name}-1-a1-abc" for name in ("c2", "r01", "r03")]


class ListTests(unittest.TestCase):
    def test_the_list_has_all_open_fits_in_the_registered_order(self):
        listed = tomllib.loads(LIST.read_text(encoding="utf-8"))
        spec = tomllib.loads(search.SPEC.read_text(encoding="utf-8"))
        # The search had started c2, r01, r02 and r03.
        self.assertEqual([*listed["recipes"]], [*spec["recipes"]][4:])
        self.assertEqual(listed["seed"], spec["search"]["fit_seeds"][0])
        for name, made in listed["recipes"].items():
            settings = {**spec["fixed"], **spec["recipes"][name]}
            run = search.Run(1, name, 1, "stage1", 3, settings)
            text = search.recipe(spec, run).encode()
            self.assertEqual(hashlib.sha256(text).hexdigest(), made)


class QueueTests(unittest.TestCase):
    """The training machine is another folder. "down" cuts the connection."""

    def setUp(self):
        test_search.FullRunTests.setUp(self)  # type: ignore[arg-type]
        self.gpu = self.root / "gpu"
        self.down, self.hold = self.root / "down", self.root / "hold"
        ssh = self.root / "ssh"
        ssh.write_text(
            f"#!/usr/bin/env bash\n[[ ! -e {self.down} ]] || exit 255\n"
            'exec bash -c "$1"\n'
        )
        ssh.chmod(0o700)
        self.site["ssh"] = [str(ssh)]
        # A fit waits here for a free card, as long as "hold" exists.
        (self.root / "bin" / "nvidia-smi").write_text(
            "#!/usr/bin/env bash\n"
            f"while [[ -e {self.hold} ]]; do sleep 0.05; done\n"
        )
        base = self.root / "base"
        (base / "tokenizer.json").write_text("words")
        self.spec["baselines"]["base"]["sha256"] = sha256(
            base / "model.safetensors"
        )
        self.spec["export"]["vocabulary_sha256"] = sha256(
            base / "tokenizer.json"
        )
        self.list = self.root / "list.toml"
        lines = ['commit = "abc"', "stage = 1", 'data = "stage1"', "seed = 1"]
        lines += ["stop_epoch = 3", "[recipes]"]
        for name in self.spec["recipes"]:
            text = search.recipe(self.spec, self.run_of(name)).encode()
            lines.append(f'{name} = "{hashlib.sha256(text).hexdigest()}"')
        self.list.write_text("\n".join(lines))
        self.lab = search.Lab(self.spec, self.site)
        self.lab.prepare()
        with contextlib.redirect_stdout(io.StringIO()):
            search.pilot(self.spec, self.lab)
        self.queue = fit_queue.Queue(self.spec, self.site, self.list)
        self.log = self.gpu / self.queue.queue.name / "log"

    def git(self, *args):
        if args[0] == "show":
            return (search.REPO / args[1].split(":")[1]).read_bytes()
        return self.answers[args[0]]

    def run_of(self, name):
        settings = {**self.spec["fixed"], **self.spec["recipes"][name]}
        return search.Run(1, name, 1, "stage1", 3, settings)

    def fits(self):
        """Return the folders of the fits that ran after the pilot."""
        made = (self.root / "fits").read_text().split()
        return [f"{attempt}-abc" for attempt in made if attempt[:2] == "s1"]

    def wait_for(self, text):
        for _ in range(600):
            if self.log.exists() and text in self.log.read_text():
                return
            time.sleep(0.05)
        self.fail(f"the queue didn't write: {text}")

    def collect(self):
        """Run the search until it needs the grades of stage 1."""
        with (
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(search.Stop, "grade .*stage-1"),
        ):
            search.search(self.spec, search.Lab(self.spec, self.site))
        return [row for row in self.lab.rows() if row["stage"] == "1"]

    def times(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.queue.times()
        return list(csv.DictReader(io.StringIO(output.getvalue())))

    def test_a_lost_connection_does_not_stop_the_fits(self):
        self.hold.touch()
        self.queue.begin()
        self.wait_for(f"started {FITS[0]}")
        self.down.touch()
        with self.assertRaises(subprocess.CalledProcessError):
            search.search(self.spec, self.lab)
        self.assertEqual(self.fits(), [])
        self.hold.unlink()
        self.wait_for("finished")
        # The second one crashes. That doesn't stop the third.
        self.assertEqual(self.fits(), FITS)
        self.assertIn(f"ended {FITS[1]} 1\n", self.log.read_text())
        for fit in (FITS[0], FITS[2]):
            weights = self.gpu / fit / "weights"
            self.assertEqual(len([*weights.glob("*.safetensors")]), 3)
        self.down.unlink()
        rows = self.collect()
        again = "s1-r01-1-a2-abc"
        self.assertEqual(self.fits(), [*FITS, again])
        self.assertEqual(
            [(row["run"], row["attempt"], row["status"]) for row in rows],
            [
                ("s1-c2-1", "1", "done"),
                ("s1-r01-1", "1", "failed"),
                ("s1-r01-1", "2", "done"),
                ("s1-r03-1", "1", "done"),
            ],
        )
        for row in self.times():
            self.assertEqual(row["started_by"], "queue")
            self.assertEqual(row["row_written"], "after")
            self.assertLessEqual(row["began"], row["ended"])

    def test_the_queue_waits_for_a_fit_of_the_search(self):
        self.hold.touch()
        run = self.run_of("c2")
        row = {"run": run.key, "attempt": "1", "commit": "abc"}
        self.lab.start(run, row, self.lab.gpu_folder / FITS[0])
        self.queue.begin()
        self.hold.unlink()
        self.wait_for("finished")
        self.assertEqual(self.fits(), FITS)
        made = [row["started_by"] for row in self.times()]
        self.assertEqual(made, ["search", "queue", "queue"])

    def test_two_failures_in_a_row_stop_the_queue(self):
        with mock.patch.dict(os.environ, CRASH="s1-c2-1-a1 s1-r01-1-a1"):
            self.queue.begin()
            self.wait_for("stopped: two failures in a row")
            self.assertEqual(self.fits(), FITS[:2])
            rows = self.collect()
        self.assertEqual([row["status"] for row in rows].count("done"), 3)

    def test_a_changed_file_or_setting_starts_no_fit(self):
        text = self.list.read_text()
        self.list.write_text(text.replace('c2 = "', 'c2 = "changed'))
        with self.assertRaisesRegex(search.Stop, "other settings"):
            fit_queue.Queue(self.spec, self.site, self.list).begin()
        code = self.gpu / "code-abc" / "embedding" / "train.py"
        code.write_text(json.dumps("changed"))
        self.queue.begin()
        self.wait_for("stopped: a file isn't the registered one")
        self.assertEqual(self.fits(), [])


if __name__ == "__main__":
    unittest.main()
