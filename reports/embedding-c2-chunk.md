# Serving-style embedding fine-tuning

[Research #19](https://github.com/ThreeMonth03/depositarAI-research/issues/19) follows
the [Phase 2b comparison](phase-2b.md). The experiment keeps B-v4 and the
Phase 2b recipe fixed and changes the document inputs to serving chunks with a
384-token cap.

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

Two preparations produced the same data digest. The private pre-fit receipt
records the selection rule and the input, output, tokenizer and recipe
digests. B-v4 inherits the public-source licenses and dev and held-out
screening in the [Phase 1 ledger](phase-1-arm-b.md). Probe-screening evidence is
pending.

The generated recipe keeps FP32 AdamW, peak learning rate 0.00002,
weight decay 0.01, 5% warmup with linear decay, batch 64, microbatch 4,
query cap 48, two epochs and seed 499. The experiment compares the
first-epoch checkpoint with C1, which was also saved at the first epoch
of a two-epoch schedule. For a known positive document, the trainer
masks its alternate chunk representations in the contrastive denominator.

## Development comparison

All arms use the frozen Phase 2b dev turns and catalog chunks. The score
for each dataset is the maximum cosine across its chunks. The comparison
uses Q8_0 weights, CPU embeddings and 10,000 paired turn resamples at seed
499 for percentile 95% intervals. Query p50 measures a warm, single-query
CPU embedding request with pretokenized input. Unjudged top-ten pairs
are counted per arm and in the union so that the limits of the fixed
judgment pool are visible.

The CPU scoring check used the published Phase 2b setup's archived GPU
catalog vectors and CPU query vectors for A and C1. It verified the model
checksums, catalog offsets and query alignment across 109 turns.
Both arms had zero unjudged top-ten pairs. Scores are percentages and
paired changes are percentage points.

| Metric | Turns | A | C1 | C1 − A [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| nDCG@10 | 103 | 75.81 | 81.45 | +5.65 [+1.33, +10.28] |
| Anchor@1 | 91 | 71.43 | 75.82 | +4.40 [−4.40, +13.19] |
| Anchor@10 | 91 | 90.11 | 93.41 | +3.30 [0.00, +7.69] |
| Recall@20 | 103 | 88.51 | 92.25 | +3.74 [+1.10, +6.90] |
| Recall@50 | 103 | 93.11 | 94.71 | +1.61 [−1.85, +5.22] |

The lab training connection timed out during the SSH handshake. Candidate
fitting, peak memory, runtime, the full CPU comparison and the checkpoint
handoff are pending.

## Reproduction

Run preparation on the product CPU outside the maintenance window, with
`PRODUCT_SRC` pointing at the checkout that supplies the two product
functions and `PREPARED` pointing to a fresh private directory.

```sh
PYTHONPATH="$PRODUCT_SRC" taskset -c 16-19 nice -n 19 "$RESEARCH_PYTHON" \
  -B -m embedding.chunk_data "$B_V4" "$BASE_FP32" "$PREPARED"
```

Verify the screening ledger against the prepared inputs. Stage the prepared
training file and recipe and the research code on the lab GPU host. Under
the research GPU lock, run the Phase 2b training entry point with the
prepared data and recipe. Quantize the epoch-one checkpoint to Q8_0 with
the [Phase 2b export procedure](phase-2b.md#重現).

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
  --candidate-digest "$CANDIDATE_Q8_SHA256"
```

Set `ARM` to `A`, `C1` and `C2-chunk`. The dev gate requires a strictly
positive lower nDCG@10 endpoint for C2-chunk minus C1.
