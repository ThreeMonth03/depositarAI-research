# C1 evaluation report

This report compares [C1](../embedding/MODEL_CARD.md) Q8_0
(`6d0616c670b26201d9657267222a52a4abb09bad03f2c83d7e1ee080b84431f9`)
with the unchanged EmbeddingGemma 2 Q8_0 baseline A
(`2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135`).
Its training data is described in the [B-v4 data card](../embedding/DATA_CARD.md).

## Evaluation method

- **#499 dev vector retrieval.** Search the same 3,699-dataset catalog with
  each encoder. Rank each dataset by its highest chunk cosine. Pool top-10
  results and have two blinded reviewers apply shared 0/1/2 relevance grades,
  with coordinator adjudication. Score both arms with the same enlarged pool.
  Anchor@10 is a binary hit against adjudicated anchors. Recall is the
  fraction of judged positive datasets retrieved, averaged over eligible
  turns. Each bracketed interval uses 10,000 paired turn bootstrap resamples
  with seed 499. [Phase 2b evaluation](phase-2b.md) · [Scorer](../embedding/metrics.py)
- **CPU query latency.** Warm the common eight-thread llama.cpp Q8_0 runtime
  and replay 109 queries in the same order. Nearest-rank percentiles include
  tokenization and request overhead. The public summary contains arm
  percentiles and memory peaks. [Final Phase 2 report](phase-2-final.md)
- **Historical sealed evaluation.** The coordinator ranked vectors and
  checked pre-registered anchor@10 parity. The binary anchor interval
  below expresses the published paired bootstrap interval in units of
  turns (75 observations). The historical recall aggregates are means of
  per-turn anchor fractions, so they cannot be converted to raw recall
  counts from the published results. [Coordinator aggregate](https://github.com/ThreeMonth03/depositarAI-research/issues/1#issuecomment-7637047921)
  · [Held-out scoring code](../embedding/holdout.py)

## Required metrics

Dev retrieval point estimates are percentages and their paired differences are
percentage points (pp). Latency differences are differences of the reported
arm percentiles. The historical sealed section uses counts only.

| Metric and split | A (base) | C1 (candidate) | Paired difference [95% bootstrap CI] | n |
| --- | --- | --- | --- | --- |
| nDCG@10, dev vectors | 75.81% | 81.45% | +5.65 pp [+1.33, +10.28] | 103 turns |
| MRR@10, dev vectors | not measured — absent from final dev scoring | not measured — absent from final dev scoring | not measured — absent from final dev scoring | not measured — no MRR denominator reported |
| Anchor@1, dev vectors | not measured — final dev evaluation used cutoff 10 | not measured — final dev evaluation used cutoff 10 | not measured — final dev evaluation used cutoff 10 | 91 eligible anchored turns |
| Anchor@10, dev vectors | 90.11% | 93.41% | +3.30 pp [0.00, +7.69] | 91 turns |
| Recall@20, dev vectors | 88.51% | 92.25% | +3.74 pp [+1.10, +6.90] | 103 turns |
| Recall@50, dev vectors | 93.11% | 94.71% | +1.61 pp [−1.85, +5.22] | 103 turns |
| Per-language breakdown, dev vectors | not measured — final report only pools cross-language turns | not measured — final report only pools cross-language turns | not measured — per-language pairs unavailable | not measured — per-language denominators unavailable |
| Query latency p50 | 72.5 ms | 73.5 ms | +1.0 ms (CI not measured — paired timings not published) | 109 queries |
| Query latency p95 | 111.1 ms | 106.1 ms | −5.0 ms (CI not measured — paired timings not published) | 109 queries |
| Index size | not measured — matched index bytes not reported | not measured — matched index bytes not reported | not measured — no paired index sizes | not measured — no index-size comparison |
| #499 dev end-to-end anchor@10 | not measured — no matched #698 API result published | not measured — no matched #698 API result published | not measured — no matched #698 API result published | not measured — no matched #698 API result published |
| Sealed historical anchor@10, vectors | 67/75 | 67/75 | 0 turns [−4, +4] | 75 turns |
| Sealed historical recall@20, vectors | not measured — public aggregate is macro recall without raw counts | not measured — public aggregate is macro recall without raw counts | not measured — no recall counts to compare | 75 turns |
| Sealed historical recall@50, vectors | not measured — public aggregate is macro recall without raw counts | not measured — public aggregate is macro recall without raw counts | not measured — no recall counts to compare | 75 turns |
| Sealed graded test, vectors and end to end | pending (#821) | pending (#821) | pending (#821) | 75 planned search turns |
| Run-to-run variance | not measured — one frozen base | not measured — one training seed | not measured — no repeat comparison | not measured — no repeat set |

The pooled cross-language dev slice had 2 turns. Its nDCG@10 was 66.31%
for A and 91.31% for C1. Anchor@10, recall@20 and recall@50 were 100%
for both arms. The report gives no per-language intervals.
[Phase 2b slice results](phase-2b.md#訓練擬合與開發集表現)

## Acceptance and adoption

The research dev gate required at least +3 pp on nDCG@10 or anchor@10
with recall@50 at least unchanged by point estimate. C1 passed. Its
historical sealed vector anchor@10 met the pre-registered parity rule.
For the CPU export check, the minimum Q8_0-to-FP32 cosine was 0.999335
against a 0.999 threshold over 200 catalog chunks. The 7 h 05 min cold-build
figure belongs to A and was carried over as an estimate for C1.
[Final research report](phase-2-final.md)

Product #698 verified the artifact selection and distinct catalog recipe.
The durable candidate build, matched full-API comparison and adoption
decision remain open in the published issue. The latest adoption plan uses
#821's graded validation and test gates with the same catalog, code and
judgments in both arms. It pairs resamples by question (10,000 draws,
seed 20261215), chooses one candidate on dev, and requires the dev,
sealed and operating gates to pass. Historical vector parity and CPU
query encoding are research results, and the graded test is pending (#821).
[Product adoption issue](https://github.com/ThreeMonth03/depositarAI/issues/698)
· [Current grading and adoption protocol](https://github.com/ThreeMonth03/depositarAI/issues/821#issuecomment-7718193654)
