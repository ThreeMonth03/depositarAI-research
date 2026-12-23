"""Train the cheapest baseline: one matrix on the frozen vectors of the base.

The encoder never changes. Queries and documents go through the same matrix,
which starts as the identity, so the untrained baseline is the base itself.
The loss, the masked pairs and the order of the pairs come from the trainer.
In-house method. docs/PROTOCOL.md, section 4, has its settings.
"""

from embedding.artifacts import jsonl, sha256, write_jsonl
from embedding.prompts import document_prompt, query_prompt
from embedding.train import fit


class Projection:
    """Look up the vector of a text and multiply it by the matrix.

    `frozen` maps a token limit to its texts and their vectors. So a text has
    no vector for another limit than that of the fine-tuning.
    """

    device = "cpu"

    def __init__(self, frozen):
        import torch

        places, vectors = [], []
        for limit, (texts, part) in frozen.items():
            places += [(text, limit) for text in texts]
            vectors.append(torch.from_numpy(part))
        self.places = {key: place for place, key in enumerate(places)}
        self.vectors = torch.cat(vectors)
        size = self.vectors.shape[1]
        self.model = torch.nn.Linear(size, size, bias=False)
        torch.nn.init.eye_(self.model.weight)

    def forward(self, texts, limit):
        from torch.nn.functional import normalize

        rows = self.vectors[[self.places[text, limit] for text in texts]]
        return normalize(self.model(rows), dim=1)


def pair_texts(rows):
    """List the prompted queries and documents of the pairs, each once."""
    queries = {query_prompt(row["query"]): None for row in rows}
    documents = {
        document_prompt(doc): None
        for row in rows
        for doc in (row["document"], *row["negatives"])
    }
    return list(queries), list(documents)


def recipe(spec, final):
    """Take the settings of the final recipe, except for the fixed ones.

    The learning rate is still open.
    """
    fixed = spec["baselines"]["projection"]
    return {
        **spec["fixed"],
        **spec["recipes"][final],
        "epochs": fixed["epochs"],
        "stop_epoch": fixed["epochs"],
        "weight_decay": fixed["weight_decay"],
        "seed": fixed["seed"],
        "learning_rate": None,
    }


def train(rows, frozen, identity, config, output):
    """Fit the matrix on the CPU. The trainer writes a file for each epoch."""
    import torch

    torch.manual_seed(config["seed"])
    identity = {**identity, "config": config}
    fit(Projection(frozen), rows, output, config, identity)


def apply(matrix, source, target):
    """Multiply finished vectors, and write a receipt like that of a model."""
    import numpy as np
    from safetensors.numpy import load_file

    (receipt,) = jsonl(source.with_suffix(".receipt.jsonl"))
    if receipt["vectors_sha256"] != sha256(source):
        raise ValueError(f"{source.name} doesn't match its receipt")
    (weight,) = load_file(matrix).values()
    vectors = np.load(source) @ weight.T
    np.save(target, vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
    receipt |= {
        "weights_sha256": sha256(matrix),
        "vectors_sha256": sha256(target),
    }
    write_jsonl(target.with_suffix(".receipt.jsonl"), [receipt])
