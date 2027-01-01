"""Let the trained model answer turns before the way back to one file.

python -m reader.answer MODEL FILE ADAPTER TURNS OUT writes a reply for each
turn. `reader.turns.score --replies OUT` judges them. The final file answers
on a server that holds it to a schema, and here nothing does. So the
difference between both scores isn't the cost of the conversion alone.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from tokenizers import Tokenizer

from reader.train import example

LONGEST = 200  # tokens. The longest right reply has fewer than 100.
END = "<turn|>"


def reply(model, prompt, end):
    """Return the likeliest next tokens, one by one, until the end token."""
    given = torch.tensor([prompt], device=model.device)
    held, found = None, []
    while len(found) < LONGEST:
        out = model(
            input_ids=given,
            past_key_values=held,
            use_cache=True,
            logits_to_keep=1,
        )
        held, token = out.past_key_values, int(out.logits[0, -1].argmax())
        if token == end:
            break
        found.append(token)
        given = torch.tensor([[token]], device=model.device)
    return found


def main():
    from peft import PeftModel  # pyright: ignore

    from reader.model import load

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "file", "adapter", "turns", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    model = PeftModel.from_pretrained(
        load(args.model, args.file), args.adapter, autocast_adapter_dtype=False
    ).eval()
    end = tokenizer.token_to_id(END)
    with args.turns.open(encoding="utf-8") as turns, args.out.open("w") as out:
        for turn in map(json.loads, turns):
            tokens, after = example(tokenizer, turn | {"reply": ""})
            said = reply(model, tokens[:-after], end)
            text = tokenizer.decode(said, skip_special_tokens=False)
            out.write(json.dumps({"name": turn["name"], "reply": text}) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
