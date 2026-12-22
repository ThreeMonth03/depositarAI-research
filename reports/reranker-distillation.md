# Distilled multilingual reranker

## Correction, 2026-12-22

| Question | Answer |
| --- | --- |
| What chose the model? | nDCG@10 on 97 dev pools. Both students missed the limit of 0.88. |
| What reported the result? | The same dev pools |
| Was there a final check on other questions? | No |

What this result can't show ([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)):

- **That distillation or mmBERT can't work here.** Each student had one recipe
  and one seed. No setting was searched.
- **The exact loss in nDCG@10.** Results without a grade count as not relevant,
  and the students have more of them: 499 and 560 of 980 slots, against 376 for
  the teacher. This lowers their scores. The count of anchors at rank 1 doesn't
  depend on missing grades. It fell from 85 to 66 and 56 of 97, so the students
  are worse, but the size in nDCG@10 is uncertain.

Language models wrote the dev questions and graded the results. No person has
graded anything.

The code of this study, with its training program, is at the tag [`archive/13`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/13/reranker). It is
no longer on `main`.

## Data and recipe

The experiment builds on research main at
`00a9b4f1fc6635f4fd8bea66ad52062d2a6c789d` and reuses the private frozen #10
bundle. The verified screening chain recorded
one dev exclusion, zero probe exclusions, one coordinator sealed exclusion,
and one weak positive removed by blind review. A fresh CPU dev recheck
reproduced the screened intermediate and receipt byte for byte, including
zero overlaps on recheck. The probe receipt and the coordinator's sealed
receipt bind the remaining checks to the identical bundle. The unchanged bundle contained
7,054 query groups and 9,478 passages, with 2,399 groups carrying ordering-only
hard negatives. No data was added. The source credits, licence controls and
model terms are in the licence ledger.
[#10 data and pilot](https://github.com/ThreeMonth03/depositarAI-research/pull/11) ·
[Licence ledger](reranker-distillation-licences.md)

The FP32 shipping teacher scored all 9,478 passages with the production
`question:` and `passage:` template, a 512-token limit and a 20-pair microbatch.
The catalog and public passage text was reused as screened. Each student
trained on 2,035 ranking groups (4,081 passages). The 4,655 singletons had no
relative ranking signal. The held-in exclusion removed 364 ranking groups,
including 98 validation groups, by normalized query and source document ID.
The ranking split had 1,177 English, 821 Traditional Chinese and 37 mixed
groups. Sixteen groups came from the catalog. The remaining groups came from
the previously approved public sources. The teacher ranked the screened
positive alone first in 2,031 of the 2,035 groups.

Both mmBERT variants use one scalar head and tokenizer-native pairs, with a
384-token training cap, 512-token scoring cap, temperature 4, 0.40 hard-label
weight, two epochs, up to eight groups per optimizer step, and seed 13122026. The
research GPU used FP32 and standard CUDA operators. The small arm fine-tuned
the encoder at a peak learning rate of 2e-5. The base arm used rank-8 adapters
on QKV and output projections at 2e-4 and merged them into FP32 weights.

## Fixed-pool development and serving measurements

The cached teacher replay reproduced 0.92444783 nDCG@10 and 85/97 anchors
at rank 1. There were 98 fixed pools and 97 with a judged positive. nDCG
uses the common fixed-pool ideal with equivalent records counted once.
Unjudged records retain their rank and contribute zero judged gain. Report
unjudged top-ten positions separately because the judgments were collected
mostly on earlier ranked lists. Both students scored the identical pools
offline on product CPU at nice 19.

Serving timing uses nine synthetic 20-candidate pools across English,
Traditional Chinese and mixed text. It includes tokenization, transfers and
synchronized FP32 scoring on the same GTX 1080 Ti, four passages per forward.
One warm-up traversal precedes three timed traversals. The gate uses the p50
ratio and the p95 is reported alongside it.

| Arm | nDCG@10 | Anchor at rank 1 | Anchor in top 10 | Unjudged top-ten slots | Top-1 agreement with teacher |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVIDIA teacher | 0.924448 | 85/97 | 96/97 | 376/980 | 98/98 |
| mmBERT-small | 0.835277 | 66/97 | 93/97 | 499/980 | 68/98 |
| mmBERT-base | 0.748792 | 56/97 | 88/97 | 560/980 | 59/98 |

| Comparison | Student p50 / p95 (ms) | Teacher p50 / p95 (ms) | Student / teacher p50 | Student / teacher p95 | Student / teacher peak serving allocation (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| mmBERT-small | 125.4 / 258.5 | 1502.2 / 3094.7 | 0.0835 | 0.0835 | 611 / 5119 |
| mmBERT-base | 241.6 / 513.1 | 1502.7 / 3096.7 | 0.1608 | 0.1657 | 1277 / 5119 |

On the 98 same-source held-in groups, mmBERT-small and the teacher each put
the positive alone first in 97 groups and won 100 of 101 pair comparisons.
The coordinator CLI also scored two synthetic fixed pools inside an offline
network namespace and returned aggregate JSON. The latter checks the scorer
with both model loaders and synthetic inputs.

## GPU starts and reproducibility

The distillation code, recipe and runbook are in
[`archive/13`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/13/reranker).

| Start | UTC on December 13 | Job | Lock held (s) | Outcome |
| ---: | --- | --- | ---: | --- |
| 1 | 08:38:25 | teacher | 649 | 7,054 groups scored |
| 2 | 08:49:24 | train-small | 4 | Snapshot manifest lookup failed before the first optimizer step |
| 3 | 08:50:26 | train-small | 12 | Optional Triton compile unsupported on Pascal, zero optimizer steps |
| 4 | 08:51:50 | train-small | 472 | 2 epochs, 510 optimizer steps, then latency |
| 5 | 09:17:14 | train-base | 645 | 2 epochs, 510 optimizer steps, then latency |

The wrapper recorded 5 of 6 starts and 0.495 GPU hours by
wall time under the lock. Benchmarking ran in the same process as training.
The failing launches remain in the count. CPU work and lock-busy checks
are outside the GPU timing ledger.

| Operation | Trainable parameters | Compute wall (s) | Peak allocated / reserved (MiB) |
| --- | ---: | ---: | ---: |
| Teacher scoring | — | 647.7 | 6663 / 10980 |
| mmBERT-small training | 140,641,921 | 393.8 | 2727 / 2852 |
| mmBERT-base training | 1,402,369 | 555.6 | 1368 / 1452 |

PyTorch 2.14.1+cu126 and Transformers 4.55.4 were used on the lab GTX 1080 Ti.
The recipe pins the model and tokenizer files, training inputs, dev pools
and cached dev teacher scores. The immutable run artifacts were verified
under restricted storage.

| Artifact | SHA-256 or source commit |
| --- | --- |
| Screened group bundle | `b7185123ec4f3e71d584e7ce62e129319cb6db501c68de3adaf98f896cafa621` |
| Group bundle manifest | `b2e348c564886c94774e5ef053550dd471ca12f4b33f1b2185bce24c95bc6a55` |
| Teacher logits | `ff976ef5c8a3f72d793147d1da3df4b3b61826b2b22ea06e82d7b6934ec94b2c` |
| Training group and score join | `77d45e173727dc4b079368fde30573f61f6dcfb6d919d71de6471f8fff2d7442` |
| Fixed dev pools | `52261d6d566f19be78a49c4e7612f947a54089f4070cfb052f6b711d74602ee2` |
| Cached dev teacher scores | `7da69fe790bf5a5f40d547b06aca404593bf4970d7a96c75c550861e091a4893` |
| mmBERT-small checkpoint | `8f7884dc7afb6e6d9822cb73792f61a89067df0af2788904b6847cfb27a363c4` |
| mmBERT-base checkpoint | `d702f0b14da4192b09dee9384abe0bdcb79114a10c287d4abcdd18428c1f98a9` |
| Teacher scoring script used for the 20-pair job | `07aac289539c6b36c1f1f686fcabdd3fc01c92cc539144ee2ecbdb5f2e41f35a` |
| Student training and GPU benchmark source | `552e26c92155a3c9132467aa8230487754799881` |
| mmBERT-small development scorer source | `1c80924df32187f185476ce322a5829a34666876` |
| mmBERT-base development scorer source | `15c98296b5b80a29b59afcf2578b00cf39e3dc99` |

## Decision

Stop under the two-student early-stop rule and retain the shipping NVIDIA
reranker. The first full mmBERT-small run scored **0.835277 nDCG@10**, and the
first full mmBERT-base run scored **0.748792**. Both were below **0.88**.
Their anchor-at-rank-1 losses were 19 and 29 of 97 against the teacher.
Both cleared the latency side of the cheaper-student gate. The quality
gates remained unmet, so the coordinator's actual sealed evaluation was
untriggered and the sixth GPU start was unused.

The two candidate top tens contained 499 and 560 unjudged positions out of
980, compared with 376 for the teacher. The estimate uses the original
judgments and should be read with that coverage. Confirmed anchor-at-rank-1
counts provide a separate check of the quality drop.

- AC-1 is supported by the byte-matched fresh dev screen, prior probe and
  sealed receipts, hashed groups and logits, and the licence ledger.
- AC-2 ended at the declared early-stop rule with both full runs measured.
- AC-3 remained gated on a qualifying student. The offline coordinator tool
  and its two-pool synthetic check are included.
- AC-4 is covered by this report and the GPU start ledger.

## References

- mmBERT: Marone et al., [mmBERT: A Modern Multilingual Encoder with Annealed Language Learning](https://arxiv.org/abs/2509.06888)
- Distillation loss (matches): Hinton et al., [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- Softmax over one query's passages (matches ListNet): Cao et al., [Learning to rank: from pairwise approach to listwise approach](https://doi.org/10.1145/1273496.1273513)
- Low-rank adapters (LoRA): Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- AdamW: Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
- nDCG with exponential gain: Järvelin and Kekäläinen, [Cumulated gain-based evaluation of IR techniques](https://doi.org/10.1145/582415.582418); Burges et al., [Learning to rank using gradient descent](https://doi.org/10.1145/1102351.1102363)
