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
Two preparations produced the same data digest. The selection rule and the
data, tokenizer and recipe [digests](#digests) were recorded before the
fits.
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

## Training

The training and dev comparison used the
[experiment source at `8c24cad`](https://github.com/ThreeMonth03/depositarAI-research/commit/8c24cad65d6c858216eb13aaa176a1eb992898fb).

Both arms completed the two-epoch fits on a GTX 1080 Ti. Wall time includes model loading, training loss probes and checkpoint serialization. Peak memory is the maximum recorded by the PyTorch CUDA allocator across both epochs. The evaluation used the epoch-one Q8_0 exports.

| Arm | Wall time (min) | Peak reserved (GiB) | Peak allocated (GiB) |
| --- | ---: | ---: | ---: |
| C2-chunk | 45.82 | 8.54 | 7.76 |
| C1-refit | 32.76 | 6.48 | 5.91 |

### Digests

The trainer refuses to start if the training file does not match the digest
in its recipe.

| Artifact | SHA-256 |
| --- | --- |
| B-v4 source pairs | `880d2c2f20759331302eac5d980ebc85095b083856a436496325d6f54e1ee3fe` |
| Chunk pairs before screening | `4bd6d1fff10dc5d94fd14f1ed9aff929e3af009f4b7423ebd9c1eb0ea04e6663` |
| Screening manifest | `48be13bf21a2b9d98bd33b5bbbd2cd93b597311d899ee3c0d371c169d1b99d14` |
| C1-refit pairs | `2e5ba274021a25091693c09aca2028435ef22f25b022adf3e8b60d352395ca0f` |
| C1-refit recipe | `c2ca5d6bb7bede3e24cc738f965c2ff376c1498ff9038efcef36380129fca5be` |
| C2-chunk pairs | `6be4e999739f73f1ad15085a99ddfa9b572ceb370904a3d07731b971b0acb7f8` |
| C2-chunk recipe | `57f98cfd460b6431890e10ef036ae06acc20aa5cba00cbd22254d9c0913a4559` |
| Tokenizer | `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4` |
| Base FP32, training start | `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79` |
| C1-refit epoch one, FP32 | `579f851e967d27f150b550c0265383ab0acf969bb00f8ec041e7cc1e466bd355` |
| C2-chunk epoch one, FP32 | `d6fb52fc613a4ebf4f296f37ddb85bc59ceef651fb39437d42e2d7a8afdf2759` |
| Base Q8_0, evaluated | `2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135` |
| Archived C1 Q8_0, evaluated | `6d0616c670b26201d9657267222a52a4abb09bad03f2c83d7e1ee080b84431f9` |
| C1-refit Q8_0, evaluated | `563583b53fa50d591f3592a8a448cb08bea83b7c996a7737d81fab2dc2c87dd4` |
| C2-chunk Q8_0, evaluated | `92c88622c1c36e8405cacd5fa7f95f70a42de1e860e335405317f41ca64fc856` |

## Development comparison

All four arms used the same frozen Phase 2b dev judgments and 24,388 catalog chunks. The catalog and queries were embedded on CPU. Dataset scores used the maximum cosine across their chunks. The resumed C2-chunk catalog used verified batches from its earlier CPU run. Each paired percentile interval uses 10,000 dev-turn resamples at seed 499. Warm query p50 measures single-query requests with pretokenized input. The four timing passes ran on CPUs 4–7 at nice 19 after catalog encoding. Scores are percentages. Paired changes are in percentage points.

| Metric | Turns | Base | Archived C1 | C1-refit | C2-chunk |
| --- | --- | --- | --- | --- | --- |
| nDCG@10 | 103 | 75.71 | 81.71 | 81.76 | 82.98 |
| Anchor@1 | 91 | 71.43 | 75.82 | 76.92 | 78.02 |
| Anchor@10 | 91 | 90.11 | 93.41 | 92.31 | 93.41 |
| Recall@20 | 103 | 88.02 | 92.03 | 93.33 | 93.17 |
| Recall@50 | 103 | 93.11 | 95.04 | 96.07 | 95.74 |
| Warm query p50 (ms) | 109 | 82.8 | 80.8 | 80.3 | 89.8 |
| Unjudged top-ten pairs | 109 | 2 | 7 | 63 | 70 |

The four arms retrieved 102 distinct unjudged turn–document pairs in their combined top tens.

| Metric | C2-chunk − C1-refit | C2-chunk − Base | C2-chunk − Archived C1 |
| --- | --- | --- | --- |
| nDCG@10 | +1.22 [+0.09, +2.66] | +7.27 [+2.63, +12.06] | +1.27 [-0.92, +3.47] |
| Anchor@1 | +1.10 [+0.00, +3.30] | +6.59 [-2.20, +15.38] | +2.20 [-2.20, +6.59] |
| Anchor@10 | +1.10 [+0.00, +3.30] | +3.30 [-1.10, +8.79] | +0.00 [-3.30, +3.30] |
| Recall@20 | -0.16 [-0.49, +0.00] | +5.15 [+1.97, +8.99] | +1.14 [-0.43, +3.56] |
| Recall@50 | -0.32 [-0.97, +0.00] | +2.64 [+0.21, +5.83] | +0.70 [-0.86, +2.97] |

| Metric | C1-refit − Base | C1-refit − Archived C1 | Archived C1 − Base |
| --- | --- | --- | --- |
| nDCG@10 | +6.05 [+1.48, +10.82] | +0.05 [-2.47, +2.50] | +6.00 [+1.69, +10.59] |
| Anchor@1 | +5.49 [-3.30, +14.29] | +1.10 [-3.30, +5.49] | +4.40 [-4.40, +13.19] |
| Anchor@10 | +2.20 [-3.30, +7.69] | -1.10 [-5.49, +2.20] | +3.30 [+0.00, +7.69] |
| Recall@20 | +5.31 [+2.11, +9.15] | +1.30 [-0.16, +3.72] | +4.01 [+1.27, +7.23] |
| Recall@50 | +2.96 [+0.46, +6.20] | +1.03 [+0.00, +3.03] | +1.93 [-1.54, +5.60] |


The primary lower 95% endpoint exceeded zero. The epoch-one checkpoint was handed to the coordinator for the sealed evaluation.

## Reproduction

Run preparation on the product CPU outside the maintenance window, with
`PRODUCT_SRC` pointing at the checkout that supplies the two product
functions and `PREPARED` pointing to a fresh private directory.

```sh
PYTHONPATH="$PRODUCT_SRC" taskset -c "$RESEARCH_CPUSET" nice -n 19 "$RESEARCH_PYTHON" \
  -B -m embedding.chunk_data "$B_V4" "$BASE_FP32" "$PREPARED"
```

Apply the verified coordinator receipt to both training inputs. Set
`SCREENED` to a fresh directory within private storage.

```sh
taskset -c "$RESEARCH_CPUSET" nice -n 19 "$RESEARCH_PYTHON" -B -m embedding.chunk_screen "$SCREEN_DIR" \
  "$MANIFEST_SHA256" "$B_V4" "$PREPARED/training-chunks.jsonl" "$SCREENED"
```

Stage the two filtered training files, their recipes and the training code
on the lab GPU host. Under the research GPU lock, run `embedding.train` with
the filtered data and recipe for each arm. Release the lock between arms.
Quantize both epoch-one checkpoints to Q8_0 with the
[Phase 2b export procedure](phase-2b.md#重現).

Run the two invocations of `embedding.retrieve cpu` below for each named
arm from a loopback-only namespace at nice 19. Set `RESEARCH_CPUSET` to the
assigned research cores and run outside the 20:00–20:45 UTC maintenance
window. Use the frozen Phase 2b inputs and tokenizer and a private output
directory. Run the comparison after all four arms finish.

```sh
taskset -c "$RESEARCH_CPUSET" nice -n 19 "$RESEARCH_PYTHON" -B -m embedding.retrieve cpu \
  "$DEV/public-documents.json.gz" "$WEIGHTS" "$DEV/tokenizer.json" \
  "$WORK/$ARM-docs.npy" --port "$PORT" --server "$LLAMA_SERVER"
taskset -c "$RESEARCH_CPUSET" nice -n 19 "$RESEARCH_PYTHON" -B -m embedding.retrieve cpu \
  "$DEV/prompted-queries.json" "$WEIGHTS" "$DEV/tokenizer.json" \
  "$WORK/$ARM-queries.npy" --batch 1 --query-latency \
  --port "$PORT" --server "$LLAMA_SERVER"
taskset -c "$RESEARCH_CPUSET" nice -n 19 "$RESEARCH_PYTHON" -B -m embedding.chunk_dev "$DEV" "$DEV_CORPUS" "$WORK" \
  --refit-digest "$REFIT_Q8_SHA256" --candidate-digest "$CANDIDATE_Q8_SHA256"
```

Set `ARM` to `A`, `C1`, `C1-refit` and `C2-chunk` in turn. The dev gate
requires a strictly positive lower nDCG@10 endpoint for C2-chunk minus
C1-refit.
