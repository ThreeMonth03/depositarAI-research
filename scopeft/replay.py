"""Replay one pinned scope model and emit aggregate scores."""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import time

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from scope12.cascade import scores
from scope12.evaluate import first_turns, latencies, WARM_QUERY, warm_scope
from scope12.model_io import json_request, ScopeTransport, verify_product

PRODUCT_REVISION = "25e59b43d7da6f5f753ffd85e38074a9375a1c85"
DEV_SHA256 = "a877dbac69e612e2cfa09683a56cdb0d295ca63e8dae42ebeaf525f2ecf87b35"
CONTROLS_SHA256 = (
    "988915a3b6f32c555160bb3963e739a821f42a0776b09303d19e58b880066b89"
)
DEADLINE_SECONDS = 90
DEADLINE_GATE_TURNS = 20
DEADLINE_GATE_MAX_FAILURES = 4
DIAGNOSTIC_CAP_SECONDS = 600
CHECKPOINT_FORMAT = 2


@dataclass(frozen=True)
class Gold:
    gold: str


@dataclass(frozen=True)
class TurnResult:
    decision: str | None
    failed_at_deadline: bool = False


class ReplayTransport(ScopeTransport):
    timed_out = False
    diagnostic_replies = None

    def send(self, request, *, timeout, max_bytes):
        try:
            response = super().send(
                request, timeout=timeout, max_bytes=max_bytes
            )
        except TimeoutError:
            self.timed_out = True
            raise
        if (
            self.diagnostic_replies is not None
            and request.method == "POST"
            and response.status == 200
        ):
            self.diagnostic_replies.append(
                reply_metrics(json.loads(response.body))
            )
        return response


def reply_metrics(envelope):
    message = envelope.get("message", {})
    thinking = message.get("thinking", "")
    content = message.get("content", "").lower()
    tag = "think"
    before_close, closed, _ = content.partition(f"</{tag}>")
    prefix, opened, trace = before_close.partition(f"<{tag}>")
    tagged = trace if opened else prefix if closed else ""
    return {
        "tokens": envelope.get("eval_count"),
        "done_reason": envelope.get("done_reason"),
        "reasoning": bool(thinking.strip() or tagged.strip()),
    }


class DiagnosticCapExpired(BaseException):
    pass


def expire_diagnostic(_signum, _frame):
    raise DiagnosticCapExpired


def diagnose_turn(scope, transport, query):
    from search.api.conversation.engine import _scope_text
    from search.scope import OllamaAdapterError

    # The outer timer bounds the whole turn including any reconsideration.
    scope.deadline_seconds = DIAGNOSTIC_CAP_SECONDS + 10
    transport.diagnostic_replies = []
    previous = signal.signal(signal.SIGALRM, expire_diagnostic)
    started = time.perf_counter()
    signal.setitimer(signal.ITIMER_REAL, DIAGNOSTIC_CAP_SECONDS)
    status = "valid"
    try:
        scope.classify(_scope_text(query), initial_turn=True)
    except DiagnosticCapExpired:
        status = "capped"
    except OllamaAdapterError as error:
        status = error.code
    finally:
        elapsed = time.perf_counter() - started
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    return {
        "diagnostic_wall_seconds": elapsed,
        "diagnostic_status": status,
        "diagnostic_replies": transport.diagnostic_replies,
    }


def classify_turn(scope, transport, query):
    from search.api.conversation.engine import _scope_text
    from search.scope import OllamaAdapterError

    transport.timed_out = False
    try:
        return TurnResult(
            scope.classify(_scope_text(query), initial_turn=True)
        )
    except OllamaAdapterError as error:
        if error.code == "model_digest_mismatch":
            raise RuntimeError("the installed model digest changed") from None
        return TurnResult(
            None, transport.timed_out or error.code == "deadline_exceeded"
        )


def private_checkpoint(path):
    parent = private_directory(path.parent)
    if path.suffix != ".jsonl" or any(
        os.path.lexists(directory / ".git")
        for directory in (parent, *parent.parents)
    ):
        raise ValueError("use a private JSONL checkpoint outside any checkout")
    return parent / path.name


@contextmanager
def checkpoint_lock(path):
    lock = path.with_suffix(".lock")
    fd = os.open(lock, os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def rows_digest(rows):
    ordered = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(ordered.encode()).hexdigest()


def read_checkpoint(path, rows):
    (saved,) = jsonl(private_file(path))
    if saved.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("use a new checkpoint to record per-turn decisions")
    if saved["rows_sha256"] != rows_digest(rows):
        raise ValueError("checkpoint does not match these ordered rows")
    if len(saved["turns"]) > len(rows):
        raise ValueError("checkpoint contains too many turns")
    return saved


def replay_decisions(checkpoint, rows):
    """Return decisions in the original row order from a complete replay."""
    saved = read_checkpoint(private_checkpoint(checkpoint), rows)
    if len(saved["turns"]) != len(rows):
        raise ValueError("paired scoring requires a complete replay")
    return [turn["decision"] for turn in saved["turns"]]


def replay_progress(checkpoint, rows, identity):
    if checkpoint is not None and os.path.lexists(checkpoint):
        saved = read_checkpoint(checkpoint, rows)
        if saved["identity"] != identity:
            raise ValueError("checkpoint does not match this replay")
        return saved
    return {
        "format": CHECKPOINT_FORMAT,
        "rows_sha256": rows_digest(rows),
        "identity": identity,
        "turns": [],
    }


def first_deadline_failures(turns):
    return sum(
        turn["failed_at_deadline"] for turn in turns[:DEADLINE_GATE_TURNS]
    )


def deadline_excluded(turns):
    return (
        len(turns) >= DEADLINE_GATE_TURNS
        and first_deadline_failures(turns) > DEADLINE_GATE_MAX_FAILURES
    )


def replay_counts(rows, turns):
    gold = [Gold(row["label"]) for row in rows[: len(turns)]]
    decisions = [turn["decision"] for turn in turns]
    return {
        **scores(gold, decisions),
        **latencies([turn["elapsed_ns"] for turn in turns]),
        "failed_turns": decisions.count(None),
        "deadline_failures": sum(turn["failed_at_deadline"] for turn in turns),
        "first_twenty_deadline_failures": first_deadline_failures(turns),
        "deadline_excluded": deadline_excluded(turns),
    }


def timed_turn(classify, query):
    start = time.perf_counter_ns()
    turn = classify(query)
    return {
        "decision": turn.decision,
        "failed_at_deadline": turn.failed_at_deadline,
        "elapsed_ns": time.perf_counter_ns() - start,
    }


def score_scope(
    classify, rows, *, checkpoint=None, identity=None, batch=None, batch_size=1
):
    """Apply the common deadline gate and optionally checkpoint decisions.

    Supply a distinct run identity per model and the same ordered rows to
    load decisions for paired scoring.
    """
    if not rows:
        raise ValueError("expected at least one scored turn")
    if batch_size < 1:
        raise ValueError("expected a positive replay batch size")
    guard = nullcontext()
    if checkpoint is not None:
        if identity is None:
            raise ValueError("a checkpoint requires a run identity")
        checkpoint = private_checkpoint(checkpoint)
        guard = checkpoint_lock(checkpoint)
    with guard:
        progress = replay_progress(checkpoint, rows, identity)
        turns = progress["turns"]
        while len(turns) < len(rows) and not deadline_excluded(turns):
            start = len(turns)
            stop = start + batch_size
            if start < DEADLINE_GATE_TURNS:
                stop = min(stop, DEADLINE_GATE_TURNS)
            queries = [row["query"] for row in rows[start:stop]]
            results = (
                batch(classify, queries)
                if batch is not None
                else [timed_turn(classify, query) for query in queries]
            )
            if len(results) != len(queries):
                raise ValueError("replay batch did not return every turn")
            turns.extend(results)
            if checkpoint is not None:
                write_jsonl(checkpoint, [progress])
    return replay_counts(rows, turns)


def verify_residency(origin, digest, *, shared=False):
    models = json_request(origin, "api/ps")["models"]
    if not shared and len(models) != 1:
        raise RuntimeError("expected one warmed model")
    matching = [model for model in models if model["digest"] == digest]
    if len(matching) != 1 or matching[0]["size_vram"] != 0:
        raise RuntimeError("expected the pinned model in CPU memory")


def frozen_dev(dev, controls):
    if sha256(private_file(dev)) != DEV_SHA256:
        raise ValueError("use the frozen #12 dev split")
    if sha256(private_file(controls)) != CONTROLS_SHA256:
        raise ValueError("use the reviewed #12 dev control labels")
    rows, later = first_turns(dev, controls)
    if len(rows) != 120:
        raise ValueError("expected 120 dev first turns")
    return rows, later


def replay(args, *, rows=None, trial=None):
    """Run AC-3 unchanged or replay another frozen set of first turns."""
    from search.scope import OllamaScopeClassifier

    deadline = getattr(args, "deadline_seconds", DEADLINE_SECONDS)

    class PinnedCandidate(OllamaScopeClassifier):
        model = args.model
        model_digest = args.digest
        deadline_seconds = deadline

    transport = ReplayTransport(args.origin)
    scope = PinnedCandidate(transport=transport)
    metadata = {
        "model": args.model,
        "model_digest": args.digest,
        "ollama_version": json_request(args.origin, "api/version")["version"],
        "product_revision": PRODUCT_REVISION,
    }
    if rows is not None:
        metadata.update(trial)
    elif not args.diagnose:
        rows, later = frozen_dev(args.dev, args.controls)
        metadata.update(
            dev_digest=DEV_SHA256,
            controls_digest=CONTROLS_SHA256,
            later_turns_excluded=later,
        )
    warm_scope(scope)
    shared = getattr(args, "shared_server", False)
    verify_residency(args.origin, args.digest, shared=shared)
    if args.diagnose:
        metrics = diagnose_turn(scope, transport, WARM_QUERY)
    else:
        identity = {
            **metadata,
            "cpus": sorted(os.sched_getaffinity(0)),
            "deadline_seconds": deadline,
            "gate_turns": DEADLINE_GATE_TURNS,
            "gate_max_failures": DEADLINE_GATE_MAX_FAILURES,
        }
        metrics = score_scope(
            lambda text: classify_turn(scope, transport, text),
            rows,
            checkpoint=args.checkpoint,
            identity=identity,
        )
    verify_residency(args.origin, args.digest, shared=shared)
    return {**metrics, **metadata}


def verify_host():
    if len(os.sched_getaffinity(0)) != 4 or os.nice(0) != 19:
        raise ValueError("run with four CPU cores and nice level 19")
    verify_product(PRODUCT_REVISION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--deadline-seconds",
        type=int,
        default=DEADLINE_SECONDS,
        help="CPU transport deadline per completion",
    )
    parser.add_argument(
        "--shared-server",
        action="store_true",
        help="allow another CPU arm to stay warm",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="inspect completion metadata for a capped synthetic request",
    )
    args = parser.parse_args()
    if args.deadline_seconds <= 0:
        parser.error("--deadline-seconds must be positive")
    if args.diagnose:
        if args.dev or args.controls or args.checkpoint:
            parser.error("--diagnose only uses a built-in synthetic request")
    elif not (args.dev and args.controls and args.checkpoint):
        parser.error(
            "scored replay requires --dev, --controls and --checkpoint"
        )
    else:
        args.checkpoint = private_checkpoint(args.checkpoint)

    verify_host()
    print(json.dumps(replay(args), sort_keys=True))


if __name__ == "__main__":
    main()
