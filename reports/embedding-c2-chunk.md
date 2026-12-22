# Serving-style embedding fine-tuning

[Research #19](https://github.com/ThreeMonth03/depositarAI-research/issues/19) follows
the [Phase 2b comparison](phase-2b.md). It asks whether training on the
chunks the product actually embeds works better than training on the start
of each whole document. Four models are compared.

- **Base** is the unchanged EmbeddingGemma 2.
- **Archived C1** is the earlier fine-tune, trained on 9,030 pairs.
- **C1-refit** repeats the C1 recipe on 8,919 screened pairs, with whole
  documents cut at 192 tokens.
- **C2-chunk** uses the same 8,919 pairs, with serving chunks cut at 384
  tokens. It is unrelated to the Phase 2b checkpoint called C2.

## Correction, 2026-12-22

Four reviews for [#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26) found no error in the scores below. They did find that
some conclusions go further than the data. The old numbers are unchanged.

| Question | Answer |
| --- | --- |
| What chose the model? | The epoch was fixed before the fits. It was copied from C1, where the dev set had chosen it. |
| What reported the gain? | nDCG@10 on 103 graded turns of the same dev set |
| Was there a final check on other questions? | No |

- **The lead over C1-refit isn't established.** The 103 turns come from only 31
  families, groups of questions with the same intent, and no target dataset
  belongs to two families. Turns of one family resemble each other. With whole
  families resampled (10,000 draws, seed 499), the lead is +1.22 [−0.03, +2.84].
  The gate asked for a lower end above zero, so C2-chunk doesn't pass it this way.
- **The lead over the base is established on this dev set.** Resampled the same
  way, it is +7.27 [+1.37, +13.09]. It is +6.05 [+0.55, +11.48] for C1-refit and
  +6.00 [+0.67, +11.56] for archived C1.
- **"Serving-style" mostly means a longer token limit.** Only 27 of the 9,030
  positives come from a later chunk. The training documents are also much shorter
  than the texts in the product: the median is 140 tokens against 552. Nobody
  trained on whole documents with the 384-token limit, so the effects of the
  limit and of the chunks can't be separated.
- **Recall at 20 and 50 is the recall of known relevant results.** Of all
  results, 53% to 61% at ranks 11 to 20 and 85% to 88% at ranks 21 to 50 were
  never graded.
- **The training queries aren't questions.** In 5,906 of the 9,030 pairs, the
  query is a title or a list of tags that is copied from the document. The dev
  questions are whole sentences.
- **Follow-up turns are scored without their context.** The model saw only the
  last message. This affects 16 of the 103 turns. The base scores 37.97 on them
  and 82.65 on first turns.

The results for each language, which were missing:

| nDCG@10 | Base | Archived C1 | C1-refit | C2-chunk | Scored turns |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chinese | 76.08 | 81.31 | 80.87 | 82.27 | 89 |
| Chinese mixed with another language | 70.34 | 82.70 | 83.40 | 83.59 | 5 |
| English or other Latin script | 75.04 | 85.19 | 89.68 | 89.68 | 9 |

**Added 2026-12-22: together with keyword search, no lead over the base is
established.** The product also searches by keywords. Here, each vector ranking is
combined with BM25 at equal weight, by reciprocal rank fusion with the constant 60
over the first 50 results of each. BM25 alone scores 56.90.

| nDCG@10 | Vectors alone | With BM25 | Lead over the base with BM25 |
| --- | ---: | ---: | ---: |
| Base | 75.71 | 70.60 | |
| Archived C1 | 81.71 | 72.05 | +1.46 [−0.33, +3.37] |
| C1-refit | 81.76 | 72.80 | +2.21 [−0.39, +5.38] |
| C2-chunk | 82.98 | 73.00 | +2.41 [−0.08, +5.52] |

So the lead of +7.27 holds for vector search only. This table doesn't show that
fine-tuning has no use in a combined search either. The judges never saw the combined
rankings: 165 to 184 of the 1,090 results in their top tens have no grade and count
as not relevant, against 2 to 70 for vectors alone. The product's own weights and its
reranker aren't part of this test.

Language models wrote the questions and graded the results. No person has
graded anything.

The code of this study is at the tag [`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round),
and the exact training code at [`train-c2-chunk`](https://github.com/ThreeMonth03/depositarAI-research/tree/train-c2-chunk).

## Summary

On the development set, C2-chunk scores 7.27 nDCG@10 points above the base
model (95% interval +2.63 to +12.06) and 1.22 points above C1-refit (+0.09
to +2.66). Five limits apply.

- **Vectors only, development set only.** Datasets are ranked by embedding
  similarity alone. The product also uses keyword search and a reranker,
  and this report has no end-to-end result and no sealed test result. C1
  also gained on this development set, then
  [tied with the base on the sealed check](c1-evaluation.md#required-metrics).
- **Results nobody has graded count as not relevant.** C2-chunk had 70 of
  them in its top tens, C1-refit 63 and the base 2. See
  [Ungraded results](#ungraded-results).
- **The lead over C1-refit is small.** It comes from 20 of 103 turns, and
  one more relevant result for C1-refit could be enough to remove it.
- **There is no clear gain over archived C1.** The difference is +1.27
  points, with an interval from -0.92 to +3.47.
- **The test is mostly about the longer cap.** Both arms saw exactly the
  same input for 5,795 of the 8,919 positives. Only 27 positives used a
  chunk other than the first.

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

Both arms completed the two-epoch fits on a GTX 1080 Ti. Wall time includes
model loading, training loss probes and checkpoint serialization. Peak
memory is the maximum recorded by the PyTorch CUDA allocator across both
epochs. The evaluation used the epoch-one Q8_0 exports.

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

All four arms used the same frozen Phase 2b dev judgments and 24,388 catalog
chunks. The score for each dataset is the highest cosine across its chunks.
A result without a judgment counts as not relevant. Each paired percentile
interval uses 10,000 dev-turn resamples at seed 499. Scores are percentages.
Paired changes are in percentage points.

The catalog and queries were embedded on CPU, so the base and archived C1
scores differ slightly from the Phase 2b report, which embedded the catalog
on GPU. The C2-chunk catalog run was interrupted and resumed from batches
that were checked first. Warm query p50 measures single-query requests with
pretokenized input. The four timing passes ran on four CPU cores at nice 19
after catalog encoding.

| Metric | Turns | Base | Archived C1 | C1-refit | C2-chunk |
| --- | --- | --- | --- | --- | --- |
| nDCG@10 | 103 | 75.71 | 81.71 | 81.76 | 82.98 |
| Anchor@1 | 91 | 71.43 | 75.82 | 76.92 | 78.02 |
| Anchor@10 | 91 | 90.11 | 93.41 | 92.31 | 93.41 |
| Recall@20 | 103 | 88.02 | 92.03 | 93.33 | 93.17 |
| Recall@50 | 103 | 93.11 | 95.04 | 96.07 | 95.74 |
| Warm query p50 (ms) | 109 | 82.8 | 80.8 | 80.3 | 89.8 |
| Unjudged top-ten pairs | 109 | 2 | 7 | 63 | 70 |

The four arms retrieved 102 distinct unjudged turn–document pairs in their
combined top tens.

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

Turns from the same question are related. Resampling the 94 questions instead
of the turns, with `paired_question_bootstrap` in
[`embedding/metrics.py`](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/metrics.py), gives nDCG@10 changes of
+1.22 [+0.08, +2.65] against C1-refit and +7.27 [+2.11, +12.36] against the
base.

### Ungraded results

The judgments were frozen before C1-refit and C2-chunk existed, so many of
their new top-ten results had never been graded. The scorer gives those
results no credit, even if they are relevant.

- **Against the base, this is settled.** Product
  [#698](https://github.com/ThreeMonth03/depositarAI/issues/698) later had
  the 72 ungraded pairs from the C2-chunk and base top tens graded blind.
  71 were not relevant. One could not be decided and also counts as zero.
  Adding these grades leaves the nDCG@10 scores of both arms unchanged.
- **Against C1-refit, it is still open.** The other 30 pairs have no grade.
  24 of them appear only in C1-refit's top tens and 6 only in archived C1's.

C2-chunk scores higher than C1-refit on 12 turns, lower on 8 and the same on
83. Suppose exactly one of the 24 ungraded C1-refit results were relevant.
The interval for C2-chunk minus C1-refit would then reach zero in 15 of the
24 cases if that result had grade 1, and in 23 of 24 if it had grade 2. The
72 pairs graded so far suggest that a relevant one is unlikely, but nobody
has checked these 24.

These counts, and the count of identical inputs in the summary, come from
one-off scripts that called the repository's own functions on the stored
vectors and training files. The scripts are not in the repository.

### Required metrics not covered

The [adoption rules](../CONTRIBUTING.md#proposing-a-trained-model-for-adoption)
ask for more than this comparison measured.

| Required metric | Status |
| --- | --- |
| MRR@10 | not measured — the scorer does not compute it |
| Per-language breakdown | nDCG@10 is in the [correction](#correction-2026-12-22). The other metrics weren't measured. |
| Query latency p95 | not measured — only the median was recorded |
| Index size | not measured — no index was built |
| End-to-end anchor@10 on #499 dev | pending ([product #698](https://github.com/ThreeMonth03/depositarAI/issues/698)) |
| Sealed held-out results | pending ([product #698](https://github.com/ThreeMonth03/depositarAI/issues/698)) |
| Run-to-run spread | not measured — each arm was trained once, with one seed |

## Decision

The development gate needed the lower end of the C2-chunk minus C1-refit
interval to be above zero. It was +0.09, so C2-chunk passed and its epoch-one
checkpoint went to the coordinator. Issue #19 first named archived C1 as the
comparison. The gate moved to C1-refit before the fits, when screening
removed 111 pairs that archived C1 had trained on.

Product #698 now tests C2-chunk as its only candidate, in place of C1. This
is not a decision to adopt it. That depends on the end-to-end and sealed
checks there.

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

## References

- EmbeddingGemma 2: Schechter Vera et al., [EmbeddingGemma 2: Unified and Efficient Multimodal Representations](https://arxiv.org/abs/2610.37364)
- Contrastive loss (InfoNCE): van den Oord et al., [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748)
- GradCache: Gao et al., [Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup](https://arxiv.org/abs/2101.06983)
- AdamW: Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
- nDCG with exponential gain: Järvelin and Kekäläinen, [Cumulated gain-based evaluation of IR techniques](https://doi.org/10.1145/582415.582418); Burges et al., [Learning to rank using gradient descent](https://doi.org/10.1145/1102351.1102363)
- BM25: Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019)
- Fusion: Cormack et al., [Reciprocal rank fusion outperforms Condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114)
- Bootstrap interval: Efron and Tibshirani, [Bootstrap Methods for Standard Errors, Confidence Intervals, and Other Measures of Statistical Accuracy](https://doi.org/10.1214/ss/1177013815). The correction resamples whole families instead of single turns.
