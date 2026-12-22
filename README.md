# depositar AI research

This repository holds the model training for
[depositar AI](https://github.com/ThreeMonth03/depositarAI), a search assistant for
an open data catalog. It contains the code that builds training data, the training
code, the settings, and the reports.

Work that trains no model stays in the product repository: prompts, data cleaning,
ranking rules, and comparisons of ready-made models.

## Current state

| Study | Result | Where to read |
| --- | --- | --- |
| Embedding model, second round | Open. The protocol is fixed before the first new training run. | [#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26), [protocol](docs/PROTOCOL.md) |
| Embedding model, first round | The fine-tuned models rank better than the base model on our development questions. The product still uses the base model. The reports say what this result can't show. | [C1](reports/c1-evaluation.md), [C2-chunk](reports/embedding-c2-chunk.md), [data card](embedding/DATA_CARD.md), [model card](embedding/MODEL_CARD.md) |
| Scope classifier for the first question of a conversation | Finished. The product uses this model since [product PR #861](https://github.com/ThreeMonth03/depositarAI/pull/861). | [Report](reports/scopeft.md), [model card](scopeft/MODEL_CARD.md), [data card](scopeft/DATA_CARD.md) |
| Small scope classifier | Stopped. The small models missed the targets. | [Report](reports/scope12.md) |
| Reranker | Stopped. The trained models ranked worse than the one in the product. | [Pilot](reports/reranker-pilot.md), [distillation](reports/reranker-distillation.md) |

The code of the finished and stopped studies is no longer on `main`:

| Tag | Code |
| --- | --- |
| [`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round) | The first embedding round and the scope classifier |
| [`archive/12`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/12/scope12) | The small scope classifier with its training program |
| [`archive/13`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/13/reranker) | The reranker distillation with its training program |
| [`archive/10`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/10/reranker) | The data code and settings of the reranker pilot |

## What is where

| Folder | Content |
| --- | --- |
| `embedding/` | The embedding study: training data, training, export, retrieval and scoring |
| `reports/` | One report for each experiment, with totals only |
| `docs/` | The protocol, and templates for data cards and model cards |
| `scopeft/` | The two cards of the scope classifier |
| `scripts/` | The training script for the GPU machine, and the checks for CI |
| `tests/` | Tests on small made-up examples. They need no GPU and no private file. |

## Set up

You need Linux on x86-64, Git, Make and
[uv](https://docs.astral.sh/uv/getting-started/installation/). `uv.lock` fixes the
version of every package. uv also downloads Python 3.12 if it is missing.

```sh
git clone https://github.com/ThreeMonth03/depositarAI-research
cd depositarAI-research
make test
```

The packages are split into groups, one for each job:

| Group | Job |
| --- | --- |
| `cpu` | Encoding and scoring on a CPU, and the tests |
| `train` | Training on an Nvidia card with CUDA 12.6 |
| `data` | Building the training sets |
| `checks` | Lint, types and coverage |

`cpu` and `train` contain different builds of PyTorch, so an environment has one or
the other. For example, `uv sync --group train` prepares a training machine.

`make lint` and `make audit` also need shellcheck, actionlint and osv-scanner. These
commands install the versions that CI uses and make them available in this shell:

```sh
bash scripts/ci/install-static-tools.sh "$HOME/.local/bin"
export PATH="$HOME/.local/bin:$PATH"
```

## Run a step

Each step is one program. `uv run` starts it with the packages of its group:

```sh
uv run --group data python -B -m embedding.build --help
uv run --group train python -B -m embedding.train --help
```

From a training set to a score, the steps are:

| Program | What it does |
| --- | --- |
| `embedding.train` | Trains on pairs of a query and a document. A recipe file sets everything that can vary. |
| `embedding.inputs` | Writes the texts of a catalog and a question set, with the prompts of the product or of another model |
| `embedding.encode` | Turns texts into vectors with a full-precision model |
| `embedding.export`, `embedding.retrieve` | Convert a model to 8 bits as in the product, and make its vectors |
| `embedding.score` | Scores any number of models on one question set, alone and together with BM25 |
| `embedding.holm` | Corrects the p-values of all comparisons in the report |
| `embedding.search` | Runs the whole recipe search of the [protocol](docs/PROTOCOL.md): it starts the fits on the training machine, scores them and keeps one table of all runs. [`round2.toml`](embedding/round2.toml) has all settings. |

`embedding.score` reads a file like this one. Its paths start at its own folder:

```toml
[set]
name = "dev"
questions = "questions.json"          # split, cases with turns and families
qrels = "qrels.txt"                   # lines with question, 0, dataset, grade
corpus = "corpus.json.gz"             # datasets and their text chunks
metadata = "catalog-metadata.json"    # fields for BM25
comparisons = [["base", "r01"], ["base", "bm25"]]

[[arm]]
name = "base"
recipe = "base"
seed = 0
documents = "base-documents.npy"
queries = "base-queries.npy"

[[arm]]
name = "r01-seed1"
recipe = "r01"                        # arms with the same recipe are averaged
seed = 1
documents = "r01-seed1-documents.npy"
queries = "r01-seed1-queries.npy"
```

It stops with status 3 if a top-ten result has no grade. `--rankings FILE` writes the
rankings that the judges need. With `--allow-ungraded`, it counts such results as zero
and marks the output as descriptive. All these files stay private, outside of the
checkout.

Two files in this repository say what a run must be. Neither exists yet:

- `embedding/round2.toml` comes with the recipe search. It holds the settings of BM25 and
  the fusion, and the split of each question set. `embedding.inputs` prints the hash that
  stands there for a set. Without this file, the program doesn't start.
- `embedding/final.toml` is written before the test set is opened. The test set is scored
  once, and only if everything is as in this file. `embedding.holm` reads the result files
  and the groups of comparisons from it. The
  [protocol](docs/PROTOCOL.md#3-metrics) describes the steps of this run.

```toml
[test.sha256]                         # also qrels, undecidable, corpus, metadata
settings = "..."                      # round2.toml
questions = "..."

[[test.arm]]                          # one for each arm of the test run
recipe = "r01"
seed = 1                              # 0 for a model that this study didn't train
weights_sha256 = "..."                # also the prompts, if they aren't the product's

[results]                             # all result files, with their question set
"test.json" = "test"
"dev.json" = "dev"

[groups.primary]                      # comparisons in each result file
"test.json" = [["base", "r01"]]

[groups.baselines]
"dev.json" = [["base", "r01"], ["base", "bm25"]]
```

The programs of the first round that built the chunk training set and scored the
models are only at the tag. The
[C2-chunk report](reports/embedding-c2-chunk.md#reproduction) lists their steps.

Nobody outside can repeat the first round today:

- **Training data.** It comes from live data portals. The downloaded files aren't
  published, and no script here fetches them. The
  [data card](embedding/DATA_CARD.md#rebuilding) gives the details.
- **Questions and grades.** They stay private, because published questions could end
  up in training data. A score would then mean nothing.
- **Weights.** They aren't published. The reports give their SHA-256.

The second round has to solve the first point. See
[#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26).

## Rules

- **Never in this repository:** evaluation questions, grades, results for single
  questions, training data, vectors, weights, host names, internal addresses and
  absolute paths.
- **Training data never comes from an evaluation question.** Every training set is
  compared with the question sets, and matching rows are removed.
- **The plan comes first.** Each experiment states its question, its metrics and its
  stopping rule before it runs.
- **Base models** come from developers outside China, and their licence allows use in a
  public product.

[CONTRIBUTING.md](CONTRIBUTING.md) explains Issues and pull requests,
[STYLE.md](STYLE.md) the code style, and [SECURITY.md](SECURITY.md) what may be
published.
