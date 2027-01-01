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
| Embedding model, second round | Finished. We measured the search by vectors with 299 sealed questions, in points of nDCG@10. **The mean of three trainings** is 4.14 points better than the base model (95% interval 1.84 to 6.38), but only 0.25 points for the 48 English questions. **The one training that we publish,** r07 with seed 1, got 72.50 against 67.82, but it was worse on the English questions, 76.92 against 79.22. No person has graded these questions. In the [whole search of the product](embedding/bv5/MODEL_CARD.md#in-the-whole-search-of-the-product), r07 was slightly worse, perhaps by chance, so the product keeps the base model. | **[How to use it](embedding/bv5/page/README.md)**, [check it yourself](embedding/bv5/MODEL_CARD.md#check-it-yourself), [report](reports/embedding-second-round.md), [tables](reports/embedding-second-round-tables.md), [model card](embedding/bv5/MODEL_CARD.md), [data card](embedding/bv5/DATA_CARD.md), [protocol](docs/PROTOCOL.md) |
| Embedding model, first round | The fine-tuned models rank better than the base model on our development questions. The product still uses the base model. The reports say what this result can't show. | [C1](reports/c1-evaluation.md), [C2-chunk](reports/embedding-c2-chunk.md), [data card](embedding/DATA_CARD.md), [model card](embedding/MODEL_CARD.md) |
| Scope classifier: is a message a search for data? | Finished. On 252 messages of kinds that the training didn't have, the model got 251 right, and its base model 223. The product uses it since [product PR #861](https://github.com/ThreeMonth03/depositarAI/pull/861), today for each message that somebody types. | **[How to use it](scopeft/page/README.md)**, [check it yourself](scopeft/MODEL_CARD.md#check-it-yourself), [evaluation](reports/scopeft-r16-evaluation.md), [model card](scopeft/MODEL_CARD.md), [data card](scopeft/DATA_CARD.md), [first test whether it can work](reports/scopeft.md) |
| Question reader: what does a message to the search mean? | Finished. In the product's test, the trained model read 93 of 108 messages right, gpt-oss 20B 85, and the base model 87. The lead may be chance. The median latency was 0.57 seconds in this test, and 3.1 with gpt-oss. | **[How to use it](reader/page/README.md)**, [report](reports/question-reader.md), [model card](reader/MODEL_CARD.md), [data card](reader/DATA_CARD.md) |
| Small scope classifier | Stopped. The small models missed the targets. | [Report](reports/scope12.md) |
| Reranker, trained models | Stopped. The trained models ranked worse than the one in the product. | [Pilot](reports/reranker-pilot.md), [distillation](reports/reranker-distillation.md) |
| Reranker, graded lists | Stopped before any training. A larger model graded 1,494 lists of results. Where its grades differ from the order of the reranker, two judges too often saw no clear difference. | [Report](reports/reranker-lists.md), [data card](reports/reranker-lists-data.md) |

The code of the finished and stopped studies is no longer on `main`:

| Tag | Code |
| --- | --- |
| [`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round) | The first embedding round and the scope classifier |
| [`archive/12`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/12/scope12) | The small scope classifier with its training program |
| [`archive/13`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/13/reranker) | The reranker distillation with its training program |
| [`archive/10`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/10/reranker) | The data code and settings of the reranker pilot |
| [`archive/51`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/51/reranker) | The programs for the graded lists, with a training program that never ran on a graphics card |

Three models are public as version 1. The first two are under Apache-2.0. Of the third, our changes are under
Apache-2.0, and its base model is under OpenMDW-1.1.

| Model | What it is for | Page |
| --- | --- | --- |
| r07 | A search through descriptions of datasets by vectors alone. The product doesn't use it | [`Llama-depositarai-dataset-search-embeddinggemma-2`](https://huggingface.co/threemonth03/Llama-depositarai-dataset-search-embeddinggemma-2) |
| Scope classifier r16 | A check whether a message asks for data. The product uses it | [`depositarai-request-filter-ministral-3-8b`](https://huggingface.co/threemonth03/depositarai-request-filter-ministral-3-8b) |
| Question reader | What a message to a dataset search asks for, and what each condition in it does | [`depositarai-question-reader-nemotron-3.5-bolt-e4b`](https://huggingface.co/threemonth03/depositarai-question-reader-nemotron-3.5-bolt-e4b) |

[Publish the weights](docs/WEIGHTS.md) explains the licence of the first two and how we checked their pages.

## What is where

| Folder | Content |
| --- | --- |
| `embedding/` | The embedding study: training data, training, export, retrieval and scoring, and the [page of r07](embedding/bv5/page/README.md) for Hugging Face |
| `reader/` | The question reader: the programs for its training turns, the training on the rounded weights of the product's file, the way back to one file, both cards, and the [page](reader/page/README.md) for Hugging Face |
| `reports/` | One report for each experiment, with totals only |
| `docs/` | The protocol, the steps of the last stage, templates for data cards and model cards, and [what it takes to publish the weights](docs/WEIGHTS.md) |
| `scopeft/` | The two cards of the scope classifier, its [page](scopeft/page/README.md) for Hugging Face, its training messages, and a check with public messages |
| `scripts/` | The training script for the GPU machine, the checks for CI, and the check that follows both published pages |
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
| `tune` | Training a large model on the rounded weights of a GGUF file, on the same card |
| `data` | Building the training sets |
| `checks` | Lint, types and coverage |

`cpu` contains another build of PyTorch than `train` and `tune`, so an environment has
one or the other. For example, `uv sync --group train` prepares a training machine.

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
| `embedding.export`, `embedding.retrieve` | Write a model as a GGUF file with 32 bits, which `llama-quantize` turns into the 8 bits of the product, and make its vectors |
| `embedding.product_file` | Gives the 8-bit file of a model the languages, tags and chat template of the product's own file. The tensors stay byte for byte. |
| `embedding.score` | Scores any number of models on one question set, alone and together with BM25 |
| `embedding.holm` | Corrects the p-values of all comparisons in the report |
| `embedding.search` | Runs the whole recipe search of the [protocol](docs/PROTOCOL.md): it starts the fits on the training machine, scores them and keeps one table of all runs. [`round2.toml`](embedding/round2.toml) has all settings. |
| `embedding.public_check` | Makes the question set of the public check from the topics and grades of NTCIR-16 |
| `embedding.finals` | Makes the 8-bit files of the final models, then encodes and scores one question set with them |
| `embedding.rescore` | Scores the stages of the search again: with the same grades to compare every value, or with the final grades for the report |
| `embedding.report` | Prints the six tables of the report from the saved scores and journals, as [section 7](docs/PROTOCOL.md#7-the-report-always-contains) says |
| `embedding.projection` | Trains the cheapest baseline, one matrix on the frozen vectors of the base. `embedding.finals build` calls it. |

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

### Repeat a training and the public check

These commands train the recipe r07 and score it on public data. They need no account and
no private file. `ROOT` and `PRODUCT` are the folders of the
[data card](embedding/bv5/DATA_CARD.md#rebuild-and-maintenance), and its commands come
first. The other names in capitals are folders outside of the checkout. The programs refuse
a folder without mode 700 and a file without mode 600, also after a copy to another
machine. Plan about 20 GB for all of them.

```sh
umask 077
mkdir RUN PUBLIC VECTORS SCORES
# 1.5 GB. The training compares the hash with embedding/arm_b.toml.
uv run --group train hf download google/embeddinggemma-2 --local-dir BASE \
  --revision f9972ac22e696a105c482202646979e33e4b5a1e
# 70 minutes on a GTX 1080 Ti. Each epoch leaves a file of 1.1 GB.
uv run --group train python -B -m embedding.train \
  ROOT/ours.jsonl BASE RUN --config r07.toml
PYTHONPATH=PRODUCT:. uv run --group train --group data \
  python -B -m embedding.public_check ROOT PUBLIC
uv run --group train python -B -m embedding.inputs \
  PUBLIC/corpus.json PUBLIC/questions.json PUBLIC
for texts in documents queries; do
  uv run --group train python -B -m embedding.encode PUBLIC/$texts.json \
    BASE/model.safetensors BASE VECTORS/base-$texts.npy --device cuda
  uv run --group train python -B -m embedding.encode PUBLIC/$texts.json \
    RUN/epoch-2.safetensors BASE VECTORS/r07-$texts.npy --device cuda
done
uv run --group train python -B -m embedding.score SCORES/arms.toml SCORES/score.json
```

`r07.toml` is the recipe file of the
[model card](embedding/bv5/MODEL_CARD.md#training-recipe-and-hyperparameters). Its numbers come
from `[data]`, `[fixed]` and `[recipes]` in [`round2.toml`](embedding/round2.toml).

Write `SCORES/arms.toml` before the last command. Its `[set]` names the four files
`questions.json`, `qrels.txt`, `corpus.json` and `metadata.json` in `PUBLIC`, with
`comparisons = [["base", "r07"]]`. Two `[[arm]]` parts, `base` and `r07`, name the vectors as in
the example above. In `score.json`, the nDCG@10 is `arms.r07.vector.ndcg_at_10.mean`. PyTorch may
print that a memory allocation failed. It then frees memory and goes on.

**Expected.** On a GTX 1080 Ti with the packages of `uv.lock`, `epoch-2.safetensors` has the
`checkpoint_sha256` that [`final.toml`](embedding/final.toml) gives for r07 with seed 1. Its
nDCG@10 × 100 is 50.81, and that of the base is 42.23. Another card can give other bytes and
other scores. The three seeds of the study lie between 48.79 and 51.43 in 8 bits.

**In 8 bits,** as in the reports, this also needs the 8-bit file of the base and three archives of
[llama.cpp](https://github.com/ggml-org/llama.cpp). `round2.toml` has the SHA-256 of the
archives, and the [model card](embedding/bv5/MODEL_CARD.md#base-model-and-licence) that of the
base. `CHECKOUT` is this repository. All names in capitals must be absolute paths here:

```sh
mkdir ARCHIVES EIGHT MADE LLAMA
fetch() { curl -fL --output-dir ARCHIVES -o "$1" "$2"; }
fetch base.gguf https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/6ea3e3a309d12a4779cfda98b8c19800d2d5da71/embeddinggemma-2-Q8_0.gguf
fetch source.tar.gz https://github.com/ggml-org/llama.cpp/archive/d270642232e6a6c92a5d4522a163b95efd842b1a.tar.gz
release=https://github.com/ggml-org/llama.cpp/releases/download/b12532
fetch cuda.tar.gz $release/llama-b12532-bin-ubuntu-cuda-12.8-x64.tar.gz
fetch cpu.tar.gz $release/llama-b12532-bin-ubuntu-x64.tar.gz
tar -xf ARCHIVES/cpu.tar.gz -C LLAMA --strip-components 1
uv sync --group train
cp PUBLIC/documents.json EIGHT
cat > EIGHT/jobs.txt <<'END'
base ARCHIVES/base.gguf documents
r07 RUN/epoch-2.safetensors documents
END
# It makes the 8-bit file of r07, and encodes the documents on the graphics card.
(cd EIGHT && bash CHECKOUT/scripts/embedding-final.sh CHECKOUT MADE \
  CHECKOUT/.venv/bin/python BASE ARCHIVES/source.tar.gz ARCHIVES/cuda.tar.gz \
  embeddinggemma-2-depositar)
```

`EIGHT/r07/model.gguf` then has the SHA-256 "8 bits, as scored" of the model card. The questions
are encoded one by one on a CPU, without a network:

```sh
uv sync --group cpu
ln -s ARCHIVES/base.gguf EIGHT/base/model.gguf
for model in base r07; do
  unshare --map-root-user --net sh -c 'ip link set lo up && exec "$@"' sh \
    nice -n 19 taskset -c 0-3 .venv/bin/python -B -m embedding.retrieve cpu \
    PUBLIC/queries.json EIGHT/$model/model.gguf BASE/tokenizer.json \
    EIGHT/$model-queries.npy --batch 1 --port 38868 --server LLAMA/llama-server
done
```

A second file like `arms.toml` names the documents `EIGHT/base/documents.npy` and
`EIGHT/r07/documents.npy`, and the two files with the questions. The base gets 42.27, and r07 gets
51.35.

- Ubuntu 24.04 refuses `unshare` without root. There, the graphics card can encode the questions,
  too, and the scores are 42.58 and 51.24. This needs the packages and the server that made the
  documents, and the CUDA libraries of PyTorch:

  ```sh
  uv sync --group train
  LD_LIBRARY_PATH=$(find "$PWD/.venv" -path '*site-packages/nvidia/*' -name lib -type d -printf '%p:')
  export LD_LIBRARY_PATH
  for model in base r07; do
    .venv/bin/python -B -m embedding.retrieve gpu PUBLIC/queries.json \
      EIGHT/$model/model.gguf BASE/tokenizer.json EIGHT/$model-queries.npy \
      --batch 1 --port 38868 --server EIGHT/llama/llama-server
  done
  ```

- The released `llama-server` needs a `libstdc++` with `GLIBCXX_3.4.30`, which RHEL 9 doesn't
  have. A build from the source of the same release gives 42.27, too.
- `embedding.product_file` makes the file for the product from the unpacked source of llama.cpp,
  `EIGHT/r07/model.gguf` and `ARCHIVES/base.gguf`.

Two files say what a run must be:

- `embedding/round2.toml` has all settings, and the split of each question set.
  `embedding.inputs` prints the hash that stands there for a set.
- `embedding/final.toml` has every model and comparison of the report. After the search,
  `embedding.finals build` printed it. Only `embedding.finals run` could score the test
  set, and it did so once. [The last stage, step by step](docs/FINAL.md) has the commands.

Three more programs belong to the grading and to the report:

- `embedding.pool` packs all results without a grade for the judges, in random order.
  It adds the dataset that each question was written for, and some pairs that already
  have a grade. The packets don't show which system found a result.
- `embedding.merge_votes` packs the pairs with two different votes for a third judge, adds
  the new grades to the files of the set, and says how often the judges agreed.
- `embedding.title_words` splits the Chinese and mixed questions into two groups: those
  that share a word with the title they ask for, and those that don't. It gives the
  means of each group, but only for the ranking file that the scored result names.

The programs of the first round that built the chunk training set and scored the
models are only at the tag. The
[C2-chunk report](reports/embedding-c2-chunk.md#reproduction) lists their steps.

Nobody outside can repeat the first round today:

- **Training data.** It comes from live data portals. The downloaded files aren't
  published, and no script here fetches them. The
  [data card](embedding/DATA_CARD.md#rebuilding) gives the details.
- **Questions and grades.** They stay private, because published questions could end
  up in training data. A score would then mean nothing.
- **Weights.** Those of the first round aren't published. The reports give their SHA-256.

The second round solves the first point: its training set can be built and its training
repeated from public files, and somebody who hadn't written the code has done so. Its questions
and grades stay private, too. The
[report](reports/embedding-second-round.md#how-to-repeat-it) has the steps.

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

## Licence

Copyright (C) 2026 the contributors of depositar AI

The code is free software under the [GNU Affero General Public License](LICENSE), version 3
or any later version. You may use it, change it and pass it on, also for money. If you pass
it on, or offer a changed version as a website, you must give people your source code under
the same licence. There is no guarantee. All our texts, such as the reports, the cards and
this page, are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We
wrote parts of the code and of the texts with AI tools.

The licence of the code also covers the programs at the tags `archive/…` and the version of
the product that `uv.lock` names. Both are older than the file [LICENSE](LICENSE).

Models and training data keep their own terms. The cards name them, for the data by source:

| | Model | Training data |
| --- | --- | --- |
| Embedding model r07 | [Licence](embedding/bv5/MODEL_CARD.md#base-model-and-licence) | [Licences](embedding/bv5/DATA_CARD.md#sources-and-licences) |
| Scope classifier | [Licence](scopeft/MODEL_CARD.md#base-model-and-licence) | [Licences](scopeft/DATA_CARD.md#sources-and-licences) |
| Question reader | [Licence](reader/MODEL_CARD.md#base-model-and-licence) | [Licences](reader/DATA_CARD.md#sources-and-licences) |
| Graded lists for the reranker | None was trained | [Licences](reports/reranker-lists-data.md#sources-and-licences) |
