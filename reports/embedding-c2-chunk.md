# Serving-style embedding fine-tuning

[Research #19](https://github.com/ThreeMonth03/depositarAI-research/issues/19) follows
the [Phase 2b comparison](phase-2b.md). C2-chunk uses serving chunks with
a 384-token cap. C1-refit uses the original 192-token whole-document
recipe on the same screened B-v4 pairs. Archived C1 provides historical
context.

## Pre-fit setup

The preparation CLI imports the product checkout's length splitter and
`document_text` function. [Product source used for preparation](https://github.com/ThreeMonth03/depositarAI/commit/4d9461b48ff8ef9b74f80e099f24791af96bb6c5)

For each positive document and each of the existing
B-v4 mined negative documents, it picks the chunk with the most distinct
query character trigrams in the visible chunk body. NFKC normalization and
case folding precede matching. Queries shorter than three normalized
characters use the entire normalized query. The pinned tokenizer finds the
visible body prefix within 384 tokens, including the title, template and
special tokens. Ties use the first chunk in serving order. The 128-token
historical mining pass determined the original negative document identities.
This experiment mines within those documents at 384 tokens to preserve C1's
positive and negative document assignments.

| Prepared data | Occurrences | Selected a later chunk |
| --- | ---: | ---: |
| Positives | 9,030 | 27 |
| Explicit negatives | 662 | 2 |

The pinned tokenizer truncated 659 of 9,692 prompted chunk occurrences.
The longest input after truncation was 384 tokens. Two preparations
produced the same data digest. The private pre-fit receipt records the
selection rule and the input, output, tokenizer and recipe digests.
B-v4 inherits the public-source licenses and dev and held-out screening
in the [Phase 1 ledger](phase-1-arm-b.md). A fresh local lexical and
semantic check of the prepared data against 140 dev questions found
zero overlaps among the 9,030 pairs.

The coordinator receipt matched the frozen manifest digest. It reported
zero held-out drops and 100 probe near-duplicate drops among 8,150 query
rows. The same exclusions removed every pair and attached negative for
each dropped query in both arms.

| Screened data | Removed | Retained per arm |
| --- | ---: | ---: |
| Query rows | 100 | 8,050 |
| Positive pairs | 111 | 8,919 |
| Explicit negatives | 9 | 653 |

The filter verified that the query, positive document and ordered negative
document identities match across both input files. It preserved surviving
pair order and recorded new data and recipe digests for each arm.

The generated recipe keeps FP32 AdamW, peak learning rate 0.00002,
weight decay 0.01, 5% warmup with linear decay, batch 64, microbatch 4,
query cap 48, two epochs and seed 499. The experiment compares the
first-epoch checkpoints from the two-epoch schedules. For a known positive
document, the trainer masks its alternate chunk representations in the
contrastive denominator.

## Development comparison

All arms use the frozen Phase 2b dev turns and catalog chunks. The score
for each dataset is the maximum cosine across its chunks. The comparison
uses Q8_0 weights, CPU embeddings and 10,000 paired turn resamples at seed
499 for percentile 95% intervals. Query p50 measures a warm, single-query
CPU embedding request with pretokenized input. Unjudged top-ten pairs
are counted per arm and in the union so that the limits of the fixed
judgment pool are visible.

The control check reproduced the published Phase 2b scores from the
archived vectors. A second check re-encoded all 109 dev queries on CPU
using batch size one and reused the Phase 2b GPU catalog vectors.
Its A and C1 top-ten rankings had 3 and 5 unjudged pairs respectively.
Warm query p50 was 77.6 ms for A and 79.7 ms for C1. The table gives
this second check's scores in percent and paired changes in percentage
points.

| Metric | Turns | A | C1 | C1 − A [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| nDCG@10 | 103 | 76.09 | 81.42 | +5.33 [+1.11, +9.76] |
| Anchor@1 | 91 | 71.43 | 75.82 | +4.40 [−4.40, +13.19] |
| Anchor@10 | 91 | 91.21 | 93.41 | +2.20 [0.00, +5.49] |
| Recall@20 | 103 | 88.18 | 92.11 | +3.93 [+1.20, +7.15] |
| Recall@50 | 103 | 93.11 | 95.04 | +1.93 [−1.54, +5.60] |

The lab GTX 1080 Ti responded to an earlier check under the research GPU
lock. SSH closed before authentication during attempts to stage the screened
inputs. The two fits, peak training memory, runtime and full CPU comparison
are pending. The conditional handoff awaits the four-arm result.

## Reproduction

Run preparation on the product CPU outside the maintenance window, with
`PRODUCT_SRC` pointing at the checkout that supplies the two product
functions and `PREPARED` pointing to a fresh private directory.

```sh
PYTHONPATH="$PRODUCT_SRC" taskset -c 16-19 nice -n 19 "$RESEARCH_PYTHON" \
  -B -m embedding.chunk_data "$B_V4" "$BASE_FP32" "$PREPARED"
```

Apply the verified coordinator receipt to both training inputs. Set
`SCREENED` to a fresh directory within private storage.

```sh
"$RESEARCH_PYTHON" -B -m embedding.chunk_screen "$SCREEN_DIR" \
  "$MANIFEST_SHA256" "$B_V4" "$PREPARED/training-chunks.jsonl" "$SCREENED"
```

Stage the two filtered training files, their recipes and the training code
on the lab GPU host. Under the research GPU lock, run `embedding.train` with
the filtered data and recipe for each arm. Release the lock between arms.
Quantize both epoch-one checkpoints to Q8_0 with the
[Phase 2b export procedure](phase-2b.md#重現).

Run the two invocations of `embedding.retrieve cpu` below for each named
arm from a loopback-only namespace, on CPU cores 16–19 at nice 19, outside
20:05–20:45 UTC. Use the frozen Phase 2b inputs and tokenizer and a private
output directory.

```sh
"$RESEARCH_PYTHON" -B -m embedding.retrieve cpu \
  "$DEV/public-documents.json.gz" "$WEIGHTS" "$DEV/tokenizer.json" \
  "$WORK/$ARM-docs.npy" --port "$PORT" --server "$LLAMA_SERVER"
"$RESEARCH_PYTHON" -B -m embedding.retrieve cpu \
  "$DEV/prompted-queries.json" "$WEIGHTS" "$DEV/tokenizer.json" \
  "$WORK/$ARM-queries.npy" --batch 1 --query-latency \
  --port "$PORT" --server "$LLAMA_SERVER"
"$RESEARCH_PYTHON" -B -m embedding.chunk_dev "$DEV" "$DEV_CORPUS" "$WORK" \
  --refit-digest "$REFIT_Q8_SHA256" --candidate-digest "$CANDIDATE_Q8_SHA256"
```

Set `ARM` to `A`, `C1`, `C1-refit` and `C2-chunk` in turn. The dev gate
requires a strictly positive lower nDCG@10 endpoint for C2-chunk minus
C1-refit.
