# r07 model card

r07 is the final recipe of the second round of the embedding study
([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)). It turns search
questions and records of a data catalog into vectors. Its three trainings differ only in the
seed. **Seed 1 is the published model.**

| | |
| --- | --- |
| **Made for** | A search through descriptions of datasets by vectors alone, with questions in Traditional Chinese or Japanese |
| **Start with the base model instead** | If most questions are in English. There, seed 1 lost 2.30 points on our test and won 9.32 on the public one |
| **Compare first** | If the search also uses words or a reranker. In the [whole search of the product](#in-the-whole-search-of-the-product), r07 was slightly worse, perhaps by chance, so the product doesn't use it |
| **Not for** | Other tasks, other kinds of text, and pictures or sound. We tested only the search for datasets |
| **Licence** | Apache-2.0 for the weights and for the base model. [Each source of the training data](DATA_CARD.md#sources-and-licences) has its own |
| **A fault** | Open an [Issue](https://github.com/ThreeMonth03/depositarAI-research/issues). If it is about private data, leave out the details and ask for a private contact |

The [report](../../reports/embedding-second-round.md) explains all results. This card follows
[Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) (Mitchell et al.).

## Base model and licence

r07 adapts the text encoder of
[EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) from Google with 270 million
parameters, at revision `f9972ac22e696a105c482202646979e33e4b5a1e`
([paper](https://arxiv.org/abs/2610.37364)). The base model is under Apache-2.0. The
[data card](DATA_CARD.md#sources-and-licences) has the licences of the training data.

**The published name begins with "Llama"**, because the
[Llama 3.2 Community License](https://www.llama.com/llama3_2/license/) asks for it. The filter of the
[training data](DATA_CARD.md#models-that-took-part) used
[`nvidia/llama-nemotron-rerank-1b-v2`](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2/tree/828765652b05bd439c9789d2a6d093db1caa1443),
a reranker that NVIDIA made from Llama 3.2 1B, at revision `8287656`, under OpenMDW-1.1 and that licence. No
weights of it are in r07. [Our reading](../../docs/WEIGHTS.md#why-one-name-begins-with-llama) has the details.

The weights of seed 1 are on [Hugging Face](https://huggingface.co/threemonth03/Llama-depositarai-dataset-search-embeddinggemma-2).
[Publish the weights](../../docs/WEIGHTS.md) says why they have this licence, and [`page/`](page) has
the files that stand beside them. These are the SHA-256 of the files:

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

[B-v5](DATA_CARD.md), all 14,514 pairs. The recipe doesn't use the hard negatives of the set. No
language model wrote a query of it.

## Evaluation

### By vectors alone

r07 against the base, both in 8 bits, search by vectors. A dataset counts with its best text
part. Two columns are about r07:

- **Mean of three** averages the scores of the three seeds for each question. The study planned the
  comparison for it, so the difference and the interval belong to this column.
- **Seed 1** is the published 8-bit file alone.

Values are multiplied by 100. Intervals are 95% intervals from 10,000 bootstrap samples of whole
question families, with the seed 499. They were planned for nDCG@10 only.

| Metric and set | Base | r07, mean of three | Difference of the mean | r07, seed 1 (published) | n |
| --- | ---: | ---: | ---: | ---: | ---: |
| **nDCG@10, test (primary)** | 67.82 | 71.96 | **+4.14 [1.84, 6.38]** | 72.50 | 299 |
| nDCG@10, test, after fusion with BM25 | 53.97 | 55.90 | +1.93 [0.24, 3.67] | 55.32 | 299 |
| nDCG@10, dev | 75.82 | 81.93 | +6.11 [0.62, 11.61], no clear difference (p = 0.0900 after correction) | 82.86 | 103 |
| nDCG@10, public check | 42.27 | 50.53 | +8.25 [4.20, 12.20] | 51.35 | 104 |
| nDCG@10, public check, English | 40.49 | 48.14 | +7.65 | 49.81 | 43 |
| nDCG@10, public check, Japanese | 43.53 | 52.21 | +8.68 | 52.44 | 61 |
| MRR@10, test | 69.60 | 72.82 | +3.22 | 73.32 | 299 |
| Success@10, test: the question's own dataset is in the first ten and has the highest grade | 79.00 | 80.22 | +1.22 | 80.67 | 300 |
| Success@10, test, English | 91.67 | 88.19 | −3.47 | not in our tables | 48 |
| Recall at 20, test | 82.00 | 85.97 | +3.97 | 86.27 | 299 |
| Recall at 50, test | 88.64 | 91.54 | +2.90 | 91.96 | 299 |
| nDCG@10, test, Traditional Chinese | 63.91 | 68.20 | +4.29 | 69.57 | 199 |
| nDCG@10, test, English | 79.22 | 79.47 | +0.25 | 76.92 | 48 |
| nDCG@10, test, Japanese | 77.94 | 82.61 | +4.67 | 85.81 | 30 |
| nDCG@10, test, Chinese mixed with another language | 64.47 | 75.02 | +10.55 | 71.18 | 22 |
| Share with the own dataset in first place (anchor@1) | not measured | not measured: the protocol doesn't have it | | not measured | |

The three seeds have 72.50, 72.72 and 70.65 on the test, and 76.92, 82.95 and 78.54 on its English
questions. The [tables](../../reports/embedding-second-round-tables.md) have the other baselines, all
metrics by language, and each seed.

### In the whole search of the product

The search of the product also looks for words, and a reranker sorts the results again. On
2026-12-29, [product issue #698](https://github.com/ThreeMonth03/depositarAI/issues/698) compared the
8-bit file of seed 1 with the base in this search. Everything else stayed the same. The questions
aren't those of the study, and the values lie between 0 and 1:

| Metric and set | Base | r07, seed 1 | Difference | n |
| --- | ---: | ---: | ---: | ---: |
| **nDCG@10, sealed test** | 0.9312 | 0.9265 | **−0.0046 [−0.0418, +0.0286]** | 75 |
| **Known dataset in the first ten, sealed test** | 75 | 73 | **−2** | 75 |
| nDCG@10, dev | 0.8593 | 0.8566 | −0.0027 [−0.0127, +0.0063] | 105 |
| Known dataset in the first ten, dev | 98 | 98 | 0 | 102 |
| Time of the search stage, p95, sealed test | 6.35 s | 6.95 s | +9.5% | 75 |

**r07 failed the rule for the test,** which was set before: no fall of the mean, a lower bound of at
least −0.03, at most one known dataset less, and at most 10% more time. Only the last one was met. The
interval contains zero, so the fall can be chance. 69 of the 75 questions have exactly the same score.
The search by words and the reranker seem to even out what the vectors add.

**Status:** the study is finished. The product keeps the base model. A site of its own can
[choose r07](https://github.com/ThreeMonth03/depositarAI/blob/main/deploy/models/README.md#use-r07-instead).

### Check it yourself

Everybody can repeat the first row "public check": its 104 topics, grades and records are public. You need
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
$run hf download threemonth03/Llama-depositarai-dataset-search-embeddinggemma-2 \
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

- **The gain is one of the vectors alone.** In the whole search of the product, r07 was slightly worse.
- **The scores belong to one form of text.** It has all details of a record, as [the page](page/README.md#index-a-catalog)
  shows. Nobody measured title and description alone, or `encode_document()`.
- **No person graded the questions of this study.** Two language models wrote and graded them.
- **The lead is close to zero for English questions** (+0.25 points as the mean of three, n = 48) **and for
  records with a single text part** (−0.25 points as the mean of three, n = 124). In English,
  success@10 fell from 91.67 to 88.19 as the mean of three. The published seed 1 has 76.92 against 79.22
  of the base. Neither group was tested.
- **Fusion with BM25 at equal weight ranks far worse than the vectors alone.** This also holds for
  the base.
- **No clear difference to C1 on dev,** the model of the first round: +0.77 [−2.20, 3.82]. On the
  test set, there is a gain of 2.99 [0.82, 5.24].
- **A larger ready-made encoder has a higher score on dev,** 85.68 against 82.00, without a clear
  difference: −3.69 [−9.09, 1.98].
- **Errors in a small random sample:** 12 of the 31 test questions without a relevant result. Among many
  nearly identical project records, the model picked another county, batch or phase (5). For a Chinese
  question, it preferred Chinese records on a similar subject to the right English one (3). It missed
  places that the record calls by another name (2), and details that are a small part of a record (2).
- **Not tested:** other catalogs, Simplified Chinese, conversations of several turns on the test set,
  and Dutch, which stands in the training data.

## Serving footprint and latency

r07 has the architecture, the prompts and the vector length of the base, 768 numbers. A change
of the model needs new vectors for the whole catalog. The [page](page/README.md) has complete examples
for sentence-transformers and llama.cpp. The product cuts a long record into parts of about 800
characters.

`encode_document()` of sentence-transformers writes `title: none | text: ` before every text, because the
base model names this prompt. So it can't give a title, and the examples write the whole text themselves.
For the texts of the page's example, it gives 0.7483 and 0.4360 instead of the first row below.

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
| Time for a question of about 12 tokens | Middle value 0.19 s, longest 0.33 s, 0.20 s of processor time on average |
| Time for a text of about 180 tokens | Middle value 2.63 s, longest 8.51 s, 2.26 s of processor time on average |
| Memory while serving | At most 512 MiB, with the file |
| Size of the index | not measured — this study only measures the ranking |

**How we measured time and memory:** once, on 2026-12-30, with the published 8-bit file in `llama-server` b12532
(`-c 2048 -ub 2048`) and one thread. The processor was a Xeon E5-2620 v4 from 2016, and other programs used the
same cores. The server got the first 30 questions of the public check and 30 of its 10,649 texts at equal
distances, with at most 504 tokens, one in each request. The time includes the request. The memory is `VmHWM` of the process.
