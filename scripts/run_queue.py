"""Run the fits of a queue on the training machine, one after another.

embedding/fit_queue.py starts it in the folder of the runs. The plan has the
fits in order with their expected seconds, the command that runs a fit in its
folder, the digests of all files that a fit reads, and the seconds that are
left in the budget. The caller gives the digest of the plan.

    python3 run_queue.py QUEUE DIGEST

The queue holds the lock of each of its fits until the fit has ended. For the
search, such a fit is running. So it can't start it, and only collects it.
"""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

FREE = 8e9  # A fit leaves 3.5 GB until the search has collected it.


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def outcome(fit):
    """Return the exit code and the seconds that a fit wrote to the disk."""
    try:
        began = int((fit / "start").read_text())
        code, ended = map(int, (fit / "exit").read_text().split())
    except (FileNotFoundError, ValueError):
        return "lost", 0
    return code, ended - began


def obstacle(plan, seconds, left):
    """Return a reason not to start the next fit."""
    for name, expected in plan["files"].items():
        if digest(name) != expected:
            return f"{name} isn't the registered file"
    if seconds > left:
        return "the budget has no time for the next fit"
    if shutil.disk_usage(".").free < FREE:
        return "the disk is almost full"
    return None


def run(fit, command, lock):
    (fit / "starter").write_text("queue\n")
    with (fit / "fit.log").open("ab") as log:
        return subprocess.run(
            command,
            cwd=fit,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            pass_fds=[lock.fileno()],
        ).returncode


def work(plan, say):
    fits = {Path(name): seconds for name, seconds in plan["fits"].items()}
    locks = {fit: (fit / "lock").open("a") for fit in fits}
    for fit, lock in locks.items():
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            say(f"the search runs {fit}")
    left, failed = plan["seconds"], 0
    for fit, seconds in fits.items():
        # This waits only for a fit that the search had started before.
        fcntl.flock(locks[fit], fcntl.LOCK_EX)
        made = 0
        # After a restart of the machine, the files tell what has run.
        if not (fit / "start").exists():
            if reason := obstacle(plan, seconds, left):
                return f"stopped: {reason}"
            say(f"starts {fit}")
            made = run(fit, plan["command"], locks[fit])
        code, spent = outcome(fit)
        left -= spent
        say(f"ended {fit} {code}")
        locks[fit].close()
        failed = 0 if code == made == 0 else failed + 1
        if failed == 2:
            return "stopped: two failures in a row"
    return "finished"


def main():
    os.umask(0o077)
    queue, expected = Path(sys.argv[1]), sys.argv[2]

    def say(text):
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with (queue / "log").open("a") as stream:
            print(now, text, file=stream)

    with (queue / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        text = (queue / "plan.json").read_bytes()
        if hashlib.sha256(text).hexdigest() == expected:
            say(work(json.loads(text), say))
        else:
            say("stopped: the plan didn't arrive in full")


if __name__ == "__main__":
    main()
