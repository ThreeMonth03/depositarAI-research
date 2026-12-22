# C1 evaluation report

This report compares [C1](../embedding/MODEL_CARD.md) Q8_0
(`6d0616c670b26201d9657267222a52a4abb09bad03f2c83d7e1ee080b84431f9`)
with the unchanged EmbeddingGemma 2 Q8_0 baseline A
(`2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135`).
Its training data is described in the [B-v4 data card](../embedding/DATA_CARD.md).

## Correction, 2026-12-22

| Question | Answer |
| --- | --- |
| What chose the model? | nDCG@10 on the #499 dev set. It chose between two checkpoints of one fit. |
| What reported the gain? | The same metric on the same dev set: +5.65 points |
| Was there a final check on other questions? | Yes, on 75 held-out turns, but with anchor@10. It tied, 67 to 67. |

What this result can't show ([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)):

- **The size of the gain on new questions.** The dev set chose the checkpoint
  and also reported its gain. The held-out check used a coarser metric, so the
  tie neither confirms nor refutes the gain.
- **Exact intervals.** The 103 scored turns come from 31 families, groups of
  questions with the same intent. With whole families resampled (10,000 draws,
  seed 499), the dev gain is +5.65 pp [+0.35, +11.26].
- **Recall of all relevant datasets.** 85% to 88% of the results at ranks 21 to
  50 were never graded. Recall at 20 and 50 is the recall of the relevant
  results that are known.
- **The spread between fits.** C1 is one fit with one seed.

The table below used to say that there are no results for each language. They are now
computed from the stored rankings:

| nDCG@10, dev vectors | A | C1 | Scored turns |
| --- | ---: | ---: | ---: |
| Chinese | 76.19 | 80.98 | 89 |
| Chinese mixed with another language | 70.34 | 82.70 | 5 |
| English or other Latin script | 75.04 | 85.45 | 9 |

Only the Chinese row has enough turns to mean anything. The dev set has no
Japanese question. Language models wrote the questions and graded the results.
No person has graded anything.

The code of this study is at the tag [`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round).

## Evaluation method

- **#499 dev vector retrieval.** Search the same 3,699-dataset catalog with
  each encoder. Rank each dataset by its highest chunk cosine. Two
  independent blinded model judging sessions applied the shared 0/1/2 grades
  to new top-10 pairs, with coordinator adjudication. Both arms use the
  enlarged judgment pool. nDCG uses exponential gain `2^grade − 1` and
  log-base-2 rank discount at cutoff 10, with missing grades scored as zero
  and turns without positive judgments excluded. Anchor@10 is a binary hit
  against adjudicated anchors. Recall averages the retrieved fraction of
  judged positives over eligible turns. The percentile bootstrap resamples
  paired eligible turn differences with replacement 10,000 times at seed 499
  and takes the 2.5th and 97.5th percentiles.
  [Phase 2b evaluation](phase-2b.md) · [Scorer](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/metrics.py)
  · [Burges et al., *Learning to Rank using Gradient Descent*](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/)
  · [Efron and Tibshirani, *Bootstrap Methods for Standard Errors, Confidence Intervals, and Other Measures of Statistical Accuracy*](https://doi.org/10.1214/ss/1177013815)
- **Matched A/C1 CPU re-encode control.** #19 re-encoded the same 109 frozen
  dev queries on CPU at batch size one, reused the Phase 2b GPU catalog
  vectors and kept the judgment pool fixed. A and C1 had 3 and 5 unjudged
  top-ten pairs, respectively. The control uses the same paired resampling
  count and seed as Phase 2b.
  [CPU control report](https://github.com/ThreeMonth03/depositarAI-research/blob/8c24cad/reports/embedding-c2-chunk.md#L63-L85)
- **CPU query latency.** Warm the common eight-thread llama.cpp Q8_0 runtime
  and replay 109 queries in the same order. Nearest-rank percentiles include
  tokenization and request overhead. The public summary contains arm
  percentiles and memory peaks. [Final Phase 2 report](phase-2-final.md)
- **Historical sealed evaluation.** The coordinator ranked vectors and
  checked pre-registered anchor@10 parity. The binary anchor interval
  below expresses the published paired bootstrap interval in units of
  turns (75 observations). Historical Recall@20 and Recall@50 were
  measured as macro recall (means of per-turn anchor fractions). A count-based
  statistic is unavailable from those aggregates. [Coordinator aggregate](https://github.com/ThreeMonth03/depositarAI-research/issues/1#issuecomment-7637047921)
  · [Held-out scoring code](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/holdout.py)

## Required metrics

Dev retrieval point estimates are percentages and their paired differences are
percentage points (pp). Latency differences are differences of the reported
arm percentiles. The historical sealed section uses counts only.

| Metric and split | A (base) | C1 (candidate) | Paired difference [95% bootstrap CI] | n |
| --- | --- | --- | --- | --- |
| nDCG@10, dev vectors | 75.81% | 81.45% | +5.65 pp [+1.33, +10.28] | 103 turns |
| MRR@10, dev vectors | not measured — absent from final dev scoring | not measured — absent from final dev scoring | not measured — absent from final dev scoring | not measured — no MRR denominator reported |
| Anchor@1, Phase 2b dev vectors | not measured — Phase 2b scored Anchor@10 | not measured — Phase 2b scored Anchor@10 | not measured — Phase 2b scored Anchor@10 | 91 eligible anchored turns |
| Anchor@1, matched CPU query re-encode with fixed judgment pool | 71.43% | 75.82% | +4.40 pp [−4.40, +13.19] | 91 turns |
| Anchor@10, dev vectors | 90.11% | 93.41% | +3.30 pp [0.00, +7.69] | 91 turns |
| Recall@20, dev vectors | 88.51% | 92.25% | +3.74 pp [+1.10, +6.90] | 103 turns |
| Recall@50, dev vectors | 93.11% | 94.71% | +1.61 pp [−1.85, +5.22] | 103 turns |
| nDCG@10, Chinese, dev vectors | 76.19% | 80.98% | +4.79 pp (CI not measured) | 89 turns |
| nDCG@10, Chinese mixed with another language, dev vectors | 70.34% | 82.70% | +12.36 pp (CI not measured — too few turns) | 5 turns |
| nDCG@10, English or other Latin script, dev vectors | 75.04% | 85.45% | +10.41 pp (CI not measured — too few turns) | 9 turns |
| Other metrics for each language, dev vectors | not measured — not published | not measured — not published | not measured — not published | not measured — not published |
| nDCG@10, pooled cross-language dev | 66.31% | 91.31% | +25.00 pp (CI not measured — paired per-turn nDCG differences unavailable) | 2 turns |
| Anchor@10, pooled cross-language dev | 100% | 100% | 0.00 pp [0.00, 0.00] | 2 turns |
| Recall@20, pooled cross-language dev | 100% | 100% | 0.00 pp [0.00, 0.00] | 2 turns |
| Recall@50, pooled cross-language dev | 100% | 100% | 0.00 pp [0.00, 0.00] | 2 turns |
| Query latency p50 | 72.5 ms | 73.5 ms | +1.0 ms (CI not measured — paired timings not published) | 109 queries |
| Query latency p95 | 111.1 ms | 106.1 ms | −5.0 ms (CI not measured — paired timings not published) | 109 queries |
| Index size | not measured — matched index bytes not reported | not measured — matched index bytes not reported | not measured — no paired index sizes | not measured — no index-size comparison |
| #499 dev end-to-end anchor@10 | not measured — no matched #698 API result published | not measured — no matched #698 API result published | not measured — no matched #698 API result published | not measured — no matched #698 API result published |
| Sealed historical anchor@10, vectors | 67/75 | 67/75 | 0 turns [−4, +4] | 75 turns |
| Sealed historical recall@20, vectors | not measured — count-based statistic unavailable, macro recall measured | not measured — count-based statistic unavailable, macro recall measured | not measured — count-based difference and interval unavailable | 75 turns |
| Sealed historical recall@50, vectors | not measured — count-based statistic unavailable, macro recall measured | not measured — count-based statistic unavailable, macro recall measured | not measured — count-based difference and interval unavailable | 75 turns |
| Sealed graded test, vectors and end to end | pending (#821) | pending (#821) | pending (#821) | 75 planned search turns |
| Run-to-run variance | not measured — one frozen base | not measured — one training seed | not measured — no repeat comparison | not measured — no repeat set |

The scorer computed per-language arm means and denominators for Anchor@10,
nDCG@10, Recall@20 and Recall@50, plus paired differences and intervals.
In the pooled cross-language slice, both arms scored 100% on Anchor@10,
Recall@20 and Recall@50 across both eligible turns, so each paired turn
difference is zero. The Phase 2b bootstrap (10,000 resamples, seed 499)
gives zero-width intervals for these two observed turns.
[Per-language scorer](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/pool.py)
· [Phase 2b slice results](phase-2b.md#訓練擬合與開發集表現)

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
