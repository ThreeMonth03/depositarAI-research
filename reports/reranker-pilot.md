# Reranker pilot

The coordinator stopped the pilot under the three-start Stop rule and retained
NVIDIA `llama-nemotron-rerank-1b-v2` as the shipping reranker. Fixed-pool dev
nDCG@10 fell by 0.29 percentage points and held-in validation accuracy was unchanged.
[Coordinator decision](https://github.com/ThreeMonth03/depositarAI-research/issues/10#issuecomment-7664769434)

## Correction, 2026-12-22

| Question | Answer |
| --- | --- |
| What chose the model? | Nothing. There was one run, on 128 of the 7,054 groups. |
| What reported the result? | nDCG@10 on 97 dev pools |
| Was there a final check on other questions? | No |

What this result can't show ([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)):

- **That training can't improve the reranker.** It shows that one short run, with
  one seed and less than 2% of the data, didn't help.
- **A difference on the validation split.** The base model already puts the
  positive first in 97 of 98 groups, so only one group could still improve.
- **The exact change on dev.** 376 and 382 of the 980 top-ten slots had no grade
  and counted as not relevant. The change of −0.29 points has no interval.

Language models wrote the dev questions and graded the results. No person has
graded anything.

The scores of the supplemental set were removed on the same day. It's a single
question, and results for single questions don't belong in this repository.

The data code and the settings of the pilot are at the tag [`archive/10`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/10/reranker). They
are no longer on `main`. The program that trained the pilot isn't at any tag.

## Screened data and training

The screened bundle contained 7,054 groups and 9,478 text entries. It included
193 catalog-derived groups and 6,861 groups from public corpora, with
ordering-only hard negatives in 2,399 groups. The pilot used 128 groups for
training and 98 for same-source held-in validation. The two splits shared zero
source document IDs and zero normalized queries.

| Setting or measurement | Result |
| --- | --- |
| Base model revision | `828765652b05bd439c9789d2a6d093db1caa1443` |
| LoRA | FP32, rank 8, alpha 16, on `q_proj` and `v_proj` |
| Steps and seed | 128 optimizer steps, seed 12122026 |
| Batching and checkpointing | Microbatch 1, 512-token cap, non-reentrant checkpointing on all decoder layers |
| Optimizer | AdamW, learning rate 7.5e-5, 8 warmup steps, weight decay 0.01, gradient clipping at 1.0 |
| Loss | Pairwise softplus plus positive-only softplus weighted at 0.05 |
| Training wall time | 104.139 seconds (102.43 seconds in the training loop) |
| GTX 1080 Ti peak memory | 5,375 MiB board-wide at one-second sampling, 4,961.2 MiB allocated and 5,192.0 MiB reserved by PyTorch |

## Fixed-pool dev and held-in validation

Both arms scored the same fixed dev pools on CPU with the same tokenizer,
prompt and token cap. The primary comparison scored 98 pools, of which 97 had a
judged positive and 97 had an in-pool anchor. The supplemental pool was scored
separately.

| Measure | Base | LoRA |
| --- | ---: | ---: |
| Primary dev nDCG@10 (97 pools with a judged positive) | 0.9244 | 0.9216 |
| Primary dev anchors in the top 10 | 96/97 | 95/97 |
| Primary dev median anchor rank | 1 | 1 |
| Primary dev unjudged top-ten slots | 376 | 382 |
| Primary dev nDCG@10 (8 pools with both top tens judged and a judged positive) | 0.9498 | 0.9336 |
| Held-in validation positive alone at rank 1 | 97/98 | 97/98 |
| Held-in validation pairwise ordering accuracy (101 comparisons) | 99.01% | 99.01% |

Primary dev anchor rank improved in 1 pool, tied in 92 and worsened in 4.
Unjudged items kept their ranks and contributed no measured gain. The nDCG@10
ideal used the shared judgments for each pool. Both top tens were fully judged
in 8 primary pools with a judged positive and in the supplemental pool. Across
both snapshots, zero pools had judgments for every candidate. Coverage leaves
small effects uncertain and is insufficient for the AC-2 gate.

## Reproduction

The data code, configuration and runbook are in [`archive/10`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/10/reranker).

## Stop decision

Two starts ended before the first optimizer step. The third completed the
128-step pilot and exhausted the run-start budget. The screened-data pipeline
and this report deliver AC-1 and AC-5. Under the Stop rule, the coordinator
left AC-2 through AC-4 unpursued.

Reopening would require a fresh probe after planner fixes showing material
reranker-stage losses, a coordinator-approved budget, and blind adjudication of
both arms' top-ten results on shared fixed pools. A new candidate would still
need a gain of at least 2.00 percentage points in dev nDCG@10, with no increase
in C+D or grade-0 top-ten results at or above the calibrated band floor. The
band threshold would be calibrated on disjoint data before the full dev API and
coordinator-only held-out checks.

## References

- LoRA: Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- AdamW: Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
- Pairwise loss (matches RankNet): Burges et al., [Learning to rank using gradient descent](https://doi.org/10.1145/1102351.1102363)
- nDCG with exponential gain: Järvelin and Kekäläinen, [Cumulated gain-based evaluation of IR techniques](https://doi.org/10.1145/582415.582418); Burges et al., [Learning to rank using gradient descent](https://doi.org/10.1145/1102351.1102363)
