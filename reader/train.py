"""Train the small matrices on turns that `reader.turns.make` wrote.

python -m reader.train MODEL FILE TURNS OUT. FILE is the untouched model as
the site would run it. A run writes its state after every round of
`[training] save` steps, and the same command goes on from there.
"""

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from reader.loss import answer_loss
from reader.settings import LORA, TRAINING


def example(tokenizer, turn):
    """Return the tokens of a request with its answer, and the answer's size.

    The text is what Ollama builds from the request of the site when the
    model does not think first.
    """
    prompt = (
        f"<bos><|turn>system\n{turn['system'].strip()}<turn|>\n"
        f"<|turn>user\n{turn['user'].strip()}<turn|>\n<|turn>model\n"
    )
    first = tokenizer.encode(prompt, add_special_tokens=False).ids
    last = tokenizer.encode(
        turn["reply"] + "<turn|>\n", add_special_tokens=False
    ).ids
    return first + last, len(last)


def order(count, epochs, seed):
    """Return which example comes at each place, each once in every epoch."""
    rng, places = random.Random(seed), []
    for _ in range(epochs):
        places += rng.sample(range(count), count)
    return places


def identity(examples, file):
    """Name what a run learns from, so that it only goes on with the same.

    The tokens of the examples also say which tokenizer made them.
    """
    with file.open("rb") as stream:
        weights = hashlib.file_digest(stream, "sha256").hexdigest()
    tokens = hashlib.sha256(json.dumps(examples).encode()).hexdigest()
    settings = json.dumps([LORA, TRAINING], sort_keys=True)
    return [tokens, weights, settings]


def rate(step, steps, highest):
    """Raise the learning rate at first, then lower it to nothing."""
    warm = max(1, round(steps * TRAINING["warmup"]))
    if step < warm:
        return highest * (step + 1) / warm
    left = (step - warm) / max(1, steps - warm)
    return highest * (1 + math.cos(math.pi * left)) / 2


class Run:
    """One training run, with everything that a restart needs."""

    def __init__(self, model, examples, out, *, epochs, seed, rate, of):
        """Prepare a run. `of` is the identity of its data and weights."""
        self.model, self.examples, self.out = model, examples, out
        self.places = order(len(examples), epochs, seed)
        self.batch, self.rate = TRAINING["batch"], rate
        self.choices = [*of, epochs, seed, rate]
        self.steps = math.ceil(len(self.places) / self.batch)
        self.step = 0
        self.weights = {
            name: weight
            for name, weight in model.named_parameters()
            if weight.requires_grad
        }
        self.optimizer = torch.optim.AdamW(
            self.weights.values(), weight_decay=TRAINING["decay"]
        )

    @property
    def state(self):
        return self.out / "state.pt"

    @property
    def log(self):
        return self.out / "log.jsonl"

    def resume(self):
        """Go on from the saved step, if there is one."""
        if self.state.exists():
            held = torch.load(self.state, weights_only=True)
            if held["choices"] != self.choices:
                raise ValueError(f"{self.out} has a run of something else")
            self.step = held["step"]
            self.optimizer.load_state_dict(held["optimizer"])
            with torch.no_grad():
                for name, weight in self.weights.items():
                    weight.copy_(held["weights"][name])
        if self.log.exists():  # The steps after the saved one come again.
            rows = self.log.read_text("utf-8").splitlines(keepends=True)
            kept = [
                row for row in rows if json.loads(row)["step"] <= self.step
            ]
            self.log.write_text("".join(kept), encoding="utf-8")

    def save(self):
        part = self.state.with_suffix(".part")
        weights = {k: v.detach().cpu() for k, v in self.weights.items()}
        optimizer = self.optimizer.state_dict()
        torch.save(
            {
                "step": self.step,
                "choices": self.choices,
                "weights": weights,
                "optimizer": optimizer,
            },
            part,
        )
        part.replace(self.state)

    def one_step(self):
        """Learn from one batch, an example at a time."""
        start = self.step * self.batch
        places = self.places[start : start + self.batch]
        total = 0.0
        for place in places:
            tokens, answer = self.examples[place]
            tokens = torch.tensor(tokens, device=self.model.device)
            loss = answer_loss(self.model, tokens, answer) / len(places)
            loss.backward()
            total += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(
            self.weights.values(), TRAINING["clip"], error_if_nonfinite=True
        )
        for group in self.optimizer.param_groups:
            group["lr"] = rate(self.step, self.steps, self.rate)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.step += 1
        return total, norm.item()

    def finish(self, most=None):
        """Do the steps that are left, or at most this many.

        The adapter is written at the end, also if no step was left. So a stop
        just before that never leaves an older one.
        """
        last = min(self.steps, most or self.steps)
        with self.log.open("a", encoding="utf-8") as log:
            while self.step < last:
                begun = time.monotonic()
                loss, norm = self.one_step()
                row = {
                    "step": self.step,
                    "of": self.steps,
                    "loss": round(loss, 5),
                    "norm": round(norm, 4),
                    "seconds": round(time.monotonic() - begun, 1),
                }
                log.write(json.dumps(row) + "\n")
                log.flush()
                if self.step % TRAINING["save"] == 0 or self.step == last:
                    self.save()
        self.model.save_pretrained(self.out / "adapter")


def main():
    from reader.model import load, with_lora

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "file", "turns", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--epochs", type=int, default=TRAINING["epochs"])
    parser.add_argument("--seed", type=int, default=TRAINING["seed"])
    parser.add_argument("--rate", type=float, default=TRAINING["rate"])
    parser.add_argument("--steps", type=int, help="stop after this many")
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, exist_ok=True)

    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    with args.turns.open(encoding="utf-8") as stream:
        turns = [json.loads(line) for line in stream]
    examples = [example(tokenizer, turn) for turn in turns]
    torch.manual_seed(args.seed)
    model = with_lora(load(args.model, args.file)).train()
    model.activation_checkpointing_enable({"use_reentrant": False})
    run = Run(
        model,
        examples,
        args.out,
        epochs=args.epochs,
        seed=args.seed,
        rate=args.rate,
        of=identity(examples, args.file),
    )
    run.resume()
    run.finish(args.steps)


if __name__ == "__main__":
    main()
