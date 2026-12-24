"""Check the queue of fits against a stand-in for the training machine."""

import contextlib
import csv
import hashlib
import io
import os
import shlex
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
        # Run the original of the program that is sent, so coverage counts it.
        sent = self.root / fit_queue.SCRIPT.name
        sent.write_text(
            f"import runpy\nrunpy.run_path({str(fit_queue.SCRIPT)!r},"
            " run_name='__main__')\n"
        )
        self.enterContext(mock.patch.object(fit_queue, "SCRIPT", sent))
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
        # The queue comes from a later commit than the search.
        self.answers["rev-parse"] = b"def\n"
        self.queue = fit_queue.Queue(self.spec, self.site, self.list)
        self.answers["rev-parse"] = b"abc\n"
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
        rows = [row for row in self.lab.rows() if row["stage"] == "1"]
        return [(row["run"], row["attempt"], row["status"]) for row in rows]

    def times(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.queue.times()
        return list(csv.DictReader(io.StringIO(output.getvalue())))

    def test_a_lost_connection_does_not_stop_the_fits(self):
        self.hold.touch()
        self.queue.begin()
        self.wait_for(f"starts {FITS[0]}")
        # The queue works for the last fit, too, before it starts.
        for fit in FITS:
            self.assertEqual(self.lab.state(self.gpu / fit), ["running"])
        self.down.touch()
        with self.assertRaises(subprocess.CalledProcessError):
            search.search(self.spec, self.lab)
        self.hold.unlink()
        self.wait_for("finished")
        # The second one crashes. That doesn't stop the third.
        self.assertEqual(self.fits(), FITS)
        self.assertIn(f"ended {FITS[1]} 1\n", self.log.read_text())
        for fit in (FITS[0], FITS[2]):
            weights = self.gpu / fit / "weights"
            self.assertEqual(len([*weights.glob("*.safetensors")]), 3)
        self.down.unlink()
        rows = [
            ("s1-c2-1", "1", "done"),
            ("s1-r01-1", "1", "failed"),
            ("s1-r01-1", "2", "done"),
            ("s1-r03-1", "1", "done"),
        ]
        self.assertEqual(self.collect(), rows)
        self.assertEqual(self.fits(), [*FITS, "s1-r01-1-a2-abc"])
        for row in self.times():
            self.assertEqual(row["started_by"], "queue")
            self.assertEqual(row["row_written"], "after")
            self.assertTrue("2026" < row["began"] <= row["ended"])

    def test_the_search_collects_while_the_queue_runs(self):
        """No fit runs twice, although each side has its own commit."""
        with mock.patch.dict(os.environ, CRASH=""):
            self.queue.begin()
            self.wait_for("starts")
            rows = self.collect()
        self.assertEqual({row[1:] for row in rows}, {("1", "done")})
        self.assertEqual(self.fits(), FITS)

    def test_the_queue_waits_for_a_fit_of_the_search(self):
        self.hold.touch()
        run = self.run_of("c2")
        row = {"run": run.key, "attempt": "1", "commit": "abc"}
        self.lab.start(run, row, self.lab.gpu_folder / FITS[0])
        self.queue.begin()
        self.wait_for(f"the search runs {FITS[0]}")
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
            self.assertEqual(len(self.collect()), 5)

    def test_after_a_power_cut_the_files_tell_what_ran(self):
        """One fit succeeded, and one was lost with an empty exit file."""
        states = {FITS[0]: ("10", "0 20"), FITS[1]: ("30", "")}
        for fit, (start, end) in states.items():
            (self.gpu / fit).mkdir()
            (self.gpu / fit / "start").write_text(start)
            (self.gpu / fit / "exit").write_text(end)
        self.queue.begin()
        self.wait_for("finished")
        self.assertEqual(self.fits(), FITS[2:])
        log = self.log.read_text()
        self.assertIn(f"ended {FITS[0]} 0\n", log)
        self.assertIn(f"ended {FITS[1]} lost\n", log)

    def test_a_command_that_does_not_begin_is_a_failure(self):
        with mock.patch.dict(self.site, cpus="none"):
            self.queue.begin()
        self.wait_for("stopped: two failures in a row")
        self.assertEqual(self.fits(), [])
        self.assertEqual(self.lab.state(self.gpu / FITS[0]), [])

    def test_no_fit_starts_with_other_files_or_without_time(self):
        code = self.gpu / "code-abc" / "embedding" / "train.py"
        code.write_text("changed")
        self.queue.begin()
        self.wait_for("train.py isn't the registered file")
        lock = self.log.with_name("lock")
        subprocess.run(["flock", str(lock), "true"], check=True)
        code.write_bytes((search.REPO / "embedding/train.py").read_bytes())
        self.spec["budget"]["hours"] = self.spec["budget"]["reserve"]
        self.queue.begin()
        self.wait_for("the budget has no time")
        self.assertEqual(self.fits(), [])

    def test_the_queue_refuses_other_settings_and_another_commit(self):
        with (
            mock.patch.dict(self.spec["recipes"]["c2"], learning_rate=1),
            self.assertRaisesRegex(search.Stop, "other settings"),
        ):
            self.queue.begin()
        row = {"run": "s1-c2-1", "attempt": "1", "stage": 1, "hours": 0}
        self.lab.write({**row, "commit": "def"})
        with self.assertRaisesRegex(search.Stop, "another commit"):
            self.queue.begin()

    def test_a_transfer_that_breaks_off_leaves_no_copy(self):
        source = self.gpu / "vectors.npy"
        source.write_text("all vectors")
        cut = self.root / "cut"
        cut.write_text(
            '#!/usr/bin/env bash\nbash -c "$1" | head -c 3\nexit 255\n'
        )
        cut.chmod(0o700)
        with (
            mock.patch.dict(self.site, ssh=[str(cut)]),
            self.assertRaises(subprocess.CalledProcessError),
        ):
            self.lab.fetch(source, self.root / "copy")
        self.assertFalse((self.root / "copy" / source.name).exists())
        copy = self.lab.fetch(source, self.root / "copy")
        self.assertEqual(copy.read_text(), "all vectors")

    def test_the_command_is_that_of_the_search(self):
        run = self.run_of("c2")
        row = {"run": run.key, "attempt": "1", "commit": "abc"}
        with mock.patch.object(self.lab, "remote") as remote:
            self.lab.start(run, row, self.lab.gpu_folder / FITS[0])
        sent = remote.call_args.args[0]
        job = shlex.join(self.queue.job("stage1.jsonl", run))
        self.assertIn(job.replace(f"{self.queue.queue.name}/", ""), sent)


if __name__ == "__main__":
    unittest.main()
