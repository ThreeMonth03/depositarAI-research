"""Train the reranker to order whole lists as the teacher does.

All twenty candidates of a list make one step. They don't fit on the card
together, so the scores come first, without gradients. Then the gradient of
the loss for each score goes through the model in small parts, as in GradCache
(https://arxiv.org/abs/2101.06983).

Now and then a run saves itself and measures the lists for choosing. This
curve is there to stop a run that gets worse. It never picks a checkpoint:
only the last one of a finished run counts.
"""

import argparse
import fcntl
import json
import math
import os
import random
import time
from functools import partial
from itertools import batched
from pathlib import Path

from embedding.artifacts import (
    private_directory,
    private_file,
    sha256,
    sync,
)
from embedding.train import linear_lr
from reranker import model
from reranker.lists.compare import compare
from reranker.lists.gate import read_scores, receipt
from reranker.lists.grade import read_grades, read_lists
from reranker.lists.loss import swaps
from reranker.lists.rank import pairs
from reranker.settings import FIT, RECIPES, identity

WATCH = FIT["watch"]


def loss(scores, grades, base):
    """Order the graded pairs, and stay near the untrained scores."""
    import torch
    from torch.nn.functional import softplus

    value = FIT["anchor"] * (scores - base).square().mean()
    better, worse, weight = swaps(grades, scores.detach().cpu().numpy())
    if weight.sum():
        weight = torch.from_numpy(weight).to(scores)
        each = softplus(scores[worse] - scores[better])
        value = value + (each * weight).sum() / weight.sum()
    return value


def learn(network, tokenizer, row):
    """Add the gradients of one list. Return its loss and the untrained one."""
    import torch

    asked = pairs(row)
    with torch.no_grad():
        scores = torch.cat(
            [
                model.logits(network, tokenizer, part)
                for part in batched(asked, FIT["part"])
            ]
        )
    scores.requires_grad_()
    base = torch.tensor(row["base"]).to(scores)
    value = loss(scores, row["grades"], base)
    if not math.isfinite(value.item()):
        raise ValueError("nonfinite loss")
    value.backward()
    assert scores.grad is not None
    for part, first, slope in zip(
        batched(asked, FIT["part"]),
        scores.detach().split(FIT["part"]),
        scores.grad.split(FIT["part"]),
        strict=True,
    ):
        # A part without any slope would only cost time.
        if slope.any():
            again = model.logits(network, tokenizer, part)
            if not torch.allclose(again, first, rtol=0, atol=0.01):
                raise ValueError("the second pass gives other scores")
            again.backward(slope)
    assert not scores.grad.any() or all(
        parameter.grad is not None
        for parameter in network.parameters()
        if parameter.requires_grad
    )
    return value.item(), loss(base, row["grades"], base).item()


def same_network(config):
    """Refuse dropout. `learn` needs the same masks in both of its passes."""
    if any(value for name, value in config.items() if "drop" in name):
        raise ValueError("dropout needs the same masks in both passes")


def measure(network, tokenizer, watched):
    """Compare the order of the lists for choosing with the untrained one."""
    network.eval()
    scores = [model.predict(network, tokenizer, pairs(row)) for row in watched]
    network.train()
    grades = [row["grades"] for row in watched]
    base = [row["base"] for row in watched]
    return compare(watched, grades, base, scores)


def look(step, total, seconds, moved):
    """Print what the whole run will need. End a run that can't get there."""
    import torch

    hours = seconds * total / step / 3600
    report = {
        "step": step,
        "of": total,
        "seconds for a list": round(seconds / step, 1),
        "hours in all": round(hours, 1),
        "most GB on the card": round(
            torch.cuda.max_memory_allocated() / 1e9, 1
        ),
    }
    print(json.dumps(report), flush=True)
    if not moved:
        raise ValueError("the updates don't change the model")
    if hours > WATCH["hours"]:
        raise ValueError("the run would take too long")


def trouble(losses, curve):
    """Say why a run has to stop, or return nothing."""
    recent = losses[-WATCH["recent"] :]
    now, untrained = map(math.fsum, zip(*recent, strict=True))
    full = len(recent) == WATCH["recent"]
    if full and now > WATCH["loss"] * untrained and untrained > 0:
        return "the loss explodes"
    last = [point["gain in nDCG@10"] for point in curve[-2:]]
    if len(last) == 2 and max(last) < -WATCH["fall"]:
        return "the order gets worse"
    return None


def save(path, state):
    """Write a whole state or none."""
    import torch

    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        torch.save(state, stream)
    sync(temporary)
    temporary.replace(path)
    sync(path)


def resume(folder, run, parameters, optimizer, scheduler):
    """Go on from the last state, if there is one."""
    import torch

    files = sorted(folder.glob("step-*.pt"))
    if not files:
        return {"losses": [], "curve": [], "seconds": 0.0, "stopped": None}
    path = files[-1]
    state = torch.load(
        private_file(path), map_location="cpu", weights_only=True
    )
    step = len(state["losses"])
    if (
        state["run"] != run
        or path.name != f"step-{step:06}.pt"
        or state["scheduler"]["last_epoch"] != step
    ):
        raise ValueError("checkpoint does not match the run")
    model.restore(parameters, state["adapter"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    return state


def fit(rows, network, folder, run, learn, measure):
    """Go once through all lists, and return why the run ended.

    The same command goes on after a stop, with the same order and rates.
    """
    import torch

    total = len(rows)
    if total <= FIT["warmup"]:
        raise ValueError("not enough lists for the warmup")
    order = list(rows)
    random.Random(run["seed"]).shuffle(order)
    network.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    network.train()
    params = model.adapt(network)
    optimizer = torch.optim.AdamW(
        params.values(),
        lr=RECIPES[run["recipe"]],
        weight_decay=FIT["weight_decay"],
        foreach=False,
        fused=False,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: linear_lr(step, total, FIT["warmup"])
    )
    state = resume(folder, run, params, optimizer, scheduler)
    before = [value.detach().clone() for value in params.values()]
    losses, curve = state["losses"], state["curve"]
    spent, start = state["seconds"], time.monotonic()
    if state["stopped"] or len(losses) == total:
        return state["stopped"] or "finished"
    for step, row in enumerate(order[len(losses) :], len(losses) + 1):
        optimizer.zero_grad(set_to_none=True)
        losses.append(learn(row))
        torch.nn.utils.clip_grad_norm_(
            params.values(), FIT["clip"], error_if_nonfinite=True
        )
        optimizer.step()
        scheduler.step()
        if step == WATCH["first"]:
            moved = not all(map(torch.equal, before, params.values()))
            look(step, total, spent + time.monotonic() - start, moved)
        point = step == total or step % WATCH["every"] == 0
        if point:
            now, untrained = map(
                math.fsum, zip(*losses[-WATCH["recent"] :], strict=True)
            )
            curve.append(
                {
                    "step": step,
                    "of": total,
                    # Lists where all grades are equal have no loss.
                    "loss / untrained loss": now / untrained
                    if untrained
                    else None,
                    **measure(),
                }
            )
        stopped = trouble(losses, curve)
        if point or stopped:
            seconds = spent + time.monotonic() - start
            path = folder / f"step-{step:06}.pt"
            save(
                path,
                {
                    "run": run,
                    "losses": losses,
                    "curve": curve,
                    "seconds": seconds,
                    "stopped": stopped,
                    "adapter": {
                        k: v.detach().cpu() for k, v in params.items()
                    },
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(),
                },
            )
            report = {
                **(curve[-1] if point else {"step": step, "of": total}),
                "hours": round(seconds / 3600, 2),
                "hours left": round(seconds * (total / step - 1) / 3600, 2),
                "checkpoint_sha256": sha256(path),
            }
            print(json.dumps(report), flush=True)
        if stopped:
            return stopped
    return "finished"


def prepare(seed):
    """Set up the one card that the study uses, and name the versions."""
    import torch
    import transformers

    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability() != (6, 1)
        or "1080 Ti" not in torch.cuda.get_device_name()
    ):
        raise RuntimeError("need one Pascal card")
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }


def approved(folder):
    """Return the lists for training and for choosing, after the whole gate."""
    for name in ("check.json", "judged.json"):
        receipt(folder, name)
    lists = read_lists(folder)
    grades = read_grades(lists, folder / "grades.jsonl")
    scores = read_scores(lists, folder / "scores.jsonl")
    return [
        [
            {**row, "grades": given, "base": base}
            for row, given, base in zip(lists, grades, scores, strict=True)
            if row["split"] == split
        ]
        for split in ("train", "choose")
    ]


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="the folder of lists.jsonl")
    parser.add_argument("snapshot", type=Path, help="the six pinned files")
    parser.add_argument("output", type=Path, help="one folder for each run")
    parser.add_argument("recipe", choices=RECIPES)
    parser.add_argument("seed", type=int, choices=FIT["seeds"])
    args = parser.parse_args()
    folder = private_directory(args.folder)
    rows, watched = approved(folder)
    output = private_directory(args.output)
    with (output / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = {
            **identity(),
            **prepare(args.seed),
            "recipe": args.recipe,
            "seed": args.seed,
            "lists": len(rows),
            "lists for choosing": len(watched),
            **{
                f"{name}_sha256": sha256(folder / f"{name}.json{end}")
                for name, end in (
                    ("check", ""),
                    ("judged", ""),
                    ("cleared", "l"),
                )
            },
        }
        print(json.dumps(run), flush=True)
        network, tokenizer = model.load(args.snapshot, "cuda")
        same_network(network.config.to_dict())
        tools = network, tokenizer
        end = fit(
            rows,
            network,
            output,
            run,
            partial(learn, *tools),
            partial(measure, *tools, watched),
        )
        print(json.dumps({"end": end}))


if __name__ == "__main__":
    main()
