# r07 model card

r07 is the final recipe of the second round of the embedding study
([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)). It turns search
questions and records of a data catalog into vectors. Its three trainings differ only in the
seed. **Seed 1 is the candidate for the product.** The product still runs the unchanged base
model, and [product issue #698](https://github.com/ThreeMonth03/depositarAI/issues/698) decides
about the change.

The [report](../../reports/embedding-second-round.md) explains all results. This card follows
[Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) (Mitchell et al.).

## Base model and licence

r07 adapts the text encoder of
[EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) from Google with 270 million
parameters, at revision `f9972ac22e696a105c482202646979e33e4b5a1e`
([paper](https://arxiv.org/abs/2610.37364)). The base model is under Apache-2.0. The
[data card](DATA_CARD.md#sources-and-licences) has the licences of the training data.

The weights aren't public yet. [Publish the weights](../../docs/WEIGHTS.md) has the name and the
licence that they get, and [`page/`](page) has the files that will stand beside them. These are the
SHA-256 of the files:

| Model | Format | SHA-256 |
| --- | --- | --- |
| Base | Full precision | `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79` |
| Base | 8 bits | `2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135` |
| **r07, seed 1** | Full precision | `e38b464a8f02c92a9c8ba396fa45bf4a602561464735856a866033481c0279be` |
| **r07, seed 1** | 8 bits, as scored | `d51c79a0e32f58095881afd489082442454f341e5a79dd8d0cd6c29f5ad32b55` |
| **r07, seed 1** | 8 bits, for the product | `2751717b7c04c22bc7f67c16aaec05388d71aa3b43f08398e8cf5cb9755c9d6f` |
| r07, seed 2 | Full precision | `eae23d9baaa7ea36704628771d448493068fd532b05abd2f34900515a331d37c` |
| r07, seed 2 | 8 bits, as scored | `06f243d1d1580b50650046c899ba9b4d1d77f0e65b90e399b5c10a6bee11b69c` |
| r07, seed 3 | Full precision | `46b4d8dc008bdfbf5ac3a5147bc705e3809a12512a962301cf19c1f7c1343fb4` |
| r07, seed 3 | 8 bits, as scored | `d42d1d5ac346d6a82d746852857b2e71a6d83ad80093c25ab7c6d3912458e1d3` |

Each 8-bit file comes from the checkpoint of its seed. The program `embedding.export` and
`llama-quantize` from llama.cpp made the files that were scored. The 8-bit file of the base is
the [public file of ggml-org](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/blob/6ea3e3a309d12a4779cfda98b8c19800d2d5da71/embeddinggemma-2-Q8_0.gguf).
An own export of the base has another hash and the same score.

The file for the product has the same weights as that of seed 1.
[`embedding.product_file`](../product_file.py) copies the languages, the tags and the chat template
from the 8-bit file of the base, and checks that all weights stay the same. The study didn't score
this file, but its scores are those of seed 1. On 2026-12-29, both files gave the same vectors
for the 104 questions of the public check, byte for byte, in llama.cpp b12532 on a CPU. Its server
also cuts all 10,753 texts of this check into the same tokens as the study, so a request can send
text.

## Training recipe and hyperparameters

All weights of the encoder are trained. This recipe file is for seed 1. The command is in the
[report](../../reports/embedding-second-round.md#how-to-repeat-it).

```toml
[training]
pairs = 14514
pairs_sha256 = "c2e5a91c717be253d041a08b8bd25c2f25e895ab6839b5ff6b9f7261f25bfa43"
seed = 1
learning_rate = 2.5e-5
temperature = 0.02
negatives = 0
batch_size = 64
microbatch_size = 4
epochs = 3
stop_epoch = 2
query_tokens = 96
document_tokens = 384
weight_decay = 0.01
warmup_fraction = 0.05
```

- **Loss.** [InfoNCE](https://arxiv.org/abs/1807.03748) (van den Oord et al.): the right document
  has to win against the other documents of the batch. In-house change: a document that is known
  to answer the query too isn't counted as wrong.
- **Batch.** 64 pairs in parts of 4, with
  [gradient caching](https://arxiv.org/abs/2101.06983) (Gao et al.).
- **Optimizer.** [AdamW](https://arxiv.org/abs/1711.05101) (Loshchilov and Hutter) in full
  precision. The learning rate rises during the first 5% of the steps. Then it falls to zero over
  three epochs, but the training stops after the second one. That makes 454 steps.
- **Choice.** The recipe was the best of 16 random ones on 195 validation questions, after
  [successive halving](https://arxiv.org/abs/1502.07943) (Jamieson and Talwalkar). Then it beat
  the recipe of the first round, C2-chunk, with three seeds each. The epoch was chosen on the same
  questions. Seed 1 has the median validation score of the three.
- **Export.** [`round2.toml`](../round2.toml) has the versions and settings of the 8-bit export.

## Hardware and time

One GTX 1080 Ti with 11 GB, in full precision. Seeds 2 and 3 took 1.45 and 1.43 hours each, with
the encoding of the catalog. Seed 1 took 2.55 hours, because it ran all three epochs so that the
best one could be chosen. The whole study held the card for 77.15 hours. Peak memory: not
reported.

## Data card

[B-v5](DATA_CARD.md), all 14,514 pairs. The recipe doesn't use the hard negatives of the set.

## Evaluation

r07 against the base, both in 8 bits, search by vectors. A dataset counts with its best text
part. The scores of the three seeds are averaged for each question. Values are multiplied by 100.
Intervals are 95% intervals from 10,000 bootstrap samples of whole question families, with the
seed 499. They were planned for nDCG@10 only.

| Metric and set | Base | r07 | Difference | n |
| --- | ---: | ---: | ---: | ---: |
| **nDCG@10, test (primary)** | 67.82 | 71.96 | **+4.14 [1.84, 6.38]** | 299 |
| nDCG@10, test, after fusion with BM25 | 53.97 | 55.90 | +1.93 [0.24, 3.67] | 299 |
| nDCG@10, dev | 75.82 | 81.93 | +6.11 [0.62, 11.61], no clear difference (p = 0.0900 after correction) | 103 |
| nDCG@10, public check | 42.27 | 50.53 | +8.25 [4.20, 12.20] | 104 |
| MRR@10, test | 69.60 | 72.82 | +3.22 | 299 |
| Success@10, test: the question's own dataset is in the first ten and has the highest grade | 79.00 | 80.22 | +1.22 | 300 |
| Recall at 20, test | 82.00 | 85.97 | +3.97 | 299 |
| Recall at 50, test | 88.64 | 91.54 | +2.90 | 299 |
| nDCG@10, test, Traditional Chinese | 63.91 | 68.20 | +4.29 | 199 |
| nDCG@10, test, English | 79.22 | 79.47 | +0.25 | 48 |
| nDCG@10, test, Japanese | 77.94 | 82.61 | +4.67 | 30 |
| nDCG@10, test, Chinese mixed with another language | 64.47 | 75.02 | +10.55 | 22 |
| Spread of the seeds, nDCG@10, test | one model | 72.50, 72.72, 70.65 | | 299 |
| Share with the own dataset in first place (anchor@1) | not measured — the protocol doesn't have it | not measured — the protocol doesn't have it | | |
| Whole search of the product on dev | pending ([#698](https://github.com/ThreeMonth03/depositarAI/issues/698)) | pending ([#698](https://github.com/ThreeMonth03/depositarAI/issues/698)) | | |
| Old held-out questions of the product | pending ([#698](https://github.com/ThreeMonth03/depositarAI/issues/698)) | pending ([#698](https://github.com/ThreeMonth03/depositarAI/issues/698)) | | |

The [tables](../../reports/embedding-second-round-tables.md) have the other baselines, all
metrics by language, and each seed.

**Status:** the study is finished. The model isn't adopted.

### Check it yourself

Everybody can repeat the row "public check": its 104 topics, grades and records are public. You need
Linux on x86-64, [uv](https://docs.astral.sh/uv/getting-started/installation/), 5 GB of disk and no
account.

```sh
umask 077
git clone https://github.com/ThreeMonth03/depositarAI PRODUCT
git -C PRODUCT checkout 45b04995fbedf15113f2df3777e00b22f16a96f3
git clone https://github.com/ThreeMonth03/depositarAI-research
cd depositarAI-research
mkdir ../ROOT ../PUBLIC
run="uv run --frozen --group cpu --group data"
# 1. The base model, 1.5 GB, and r07, 1.1 GB
$run hf download google/embeddinggemma-2 --local-dir ../BASE \
  --revision f9972ac22e696a105c482202646979e33e4b5a1e
$run hf download ThreeMonth03/depositarai-dataset-search-embeddinggemma-2 \
  model.safetensors --local-dir ../R07
sha256sum ../R07/model.safetensors   # must be the one in the table above
# 2. The questions, grades and records of NTCIR-16
PYTHONPATH=../PRODUCT:. $run python -B -m embedding.public_check ../ROOT ../PUBLIC
$run python -B -m embedding.inputs ../PUBLIC/corpus.json ../PUBLIC/questions.json ../PUBLIC
# 3. The vectors of both models
for texts in queries documents; do
  $run python -B -m embedding.encode ../PUBLIC/$texts.json \
    ../BASE/model.safetensors ../BASE ../PUBLIC/base-$texts.npy --device cpu
  $run python -B -m embedding.encode ../PUBLIC/$texts.json \
    ../R07/model.safetensors ../BASE ../PUBLIC/r07-$texts.npy --device cpu
done
# 4. The scores
cp embedding/bv5/page/public-check.toml ../PUBLIC/arms.toml
$run python -B -m embedding.score ../PUBLIC/arms.toml ../PUBLIC/score.json
```

**Expected.** In `score.json`, the mean of `ndcg_at_10` in the part `vector` × 100 is 50.81 for `r07`,
42.23 for `base` and 34.13 for `bm25`, the search by words. The first two come from a GTX 1080 Ti, where
step 3 takes minutes: replace `--group cpu` by `--group train`, and `cpu` by `cuda`. On four cores of a
processor it takes hours, and the last digit can differ.

Nobody can repeat the rows "test" and "dev". Their questions stay private, because a public question
can end up in the training data of another model.

## Limits and failure cases

- **No person graded the questions of this study.** Two language models wrote and graded them.
- **The lead is close to zero for English questions** (+0.25 points, n = 48) **and for records with
  a single text part** (−0.25 points, n = 124). In English, success@10 fell from 91.67 to 88.19.
  Neither group was tested.
- **Fusion with BM25 at equal weight ranks far worse than the vectors alone.** This also holds for
  the base.
- **No clear difference to C1 on dev,** the model of the first round: +0.77 [−2.20, 3.82]. On the
  test set, there is a gain of 2.99 [0.82, 5.24].
- **A larger ready-made encoder has a higher score on dev,** 85.68 against 82.00, without a clear
  difference: −3.69 [−9.09, 1.98].
- **Errors in a small random sample** of 12 test questions without a relevant result. Among many
  nearly identical project records, the model picked another county, batch or phase. For a Chinese
  question, it preferred Chinese records on a similar subject to the right English one. It missed
  places that the record calls by another name, and details that are a small part of a record.
- **Not tested:** other catalogs, conversations of several turns on the test set, and Dutch,
  which stands in the training data.

## Serving footprint and latency

r07 has the architecture, the prompts and the vector length of the base, 768 numbers. A change
of the model needs new vectors for the whole catalog. The [page](page/README.md) has complete examples
for sentence-transformers and llama.cpp. `encode_document()` of sentence-transformers writes
`title: none | text: ` before every text, because the base model names this prompt. So it can't
give a title, and the examples write the whole text themselves.

The similarities of the page's example hardly change with the program:

| Program | Right record | Other record |
| --- | ---: | ---: |
| sentence-transformers 6.1.0, and 6.3.0 with 1 to 8 threads, full precision | 0.6970 | 0.4067 |
| The same in half precision (bfloat16) | 0.6961 | 0.4078 |
| llama.cpp b12532, 8 bits, three texts in one request | 0.6971 | 0.4071 |
| The same with one text in each request | 0.6973 | 0.4069 |

| | r07 |
| --- | --- |
| Format | 8 bits (Q8_0), GGUF for llama.cpp |
| Query latency, p50 and p95 | not measured — this study only measures the ranking |
| Memory while serving | not measured — the same reason |
| Size of the index | not measured — the same reason |
