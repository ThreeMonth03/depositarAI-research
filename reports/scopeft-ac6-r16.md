# Rank-16 QLoRA for first-turn scope classification

[Research issue #16](https://github.com/ThreeMonth03/depositarAI-research/issues/16)
compares a trained Ministral 3 8B adapter with the same zero-shot base.

## Correction, 2026-12-22

| Question | Answer |
| --- | --- |
| What chose the model? | The 120 dev turns chose the base model. Nothing chose the checkpoint: the time budget allowed only one. The inner fold of 106 turns didn't select it. |
| What reported the gain? | 252 turns from six unseen question families: 251 correct against 223, a gain of 28. The 120 dev turns show no gain: each model has 119 correct. |
| Was there a final check on other questions? | Yes: 317 fresh turns (AC-7). False refusals fell from 9 to 0 of 168. Unsafe turns caught rose from 74 to 75 of 77. Off-topic turns caught fell from 72 to 69 of 72. |

What this result can't show ([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)):

- **How well it catches unsafe questions in general.** The 30 unsafe validation
  turns are one family, and the dev set has three.
- **Exact intervals.** They resample single turns. Turns of one family resemble
  each other, so with six families the true uncertainty is larger.
- **That another recipe or seed wouldn't be better or worse.** There was one fit,
  with one seed and no search.
- **Agreement with people.** Models labelled the data, and the first of them is
  the base model itself. The records name no person who labelled anything.

The code of this study is at the tag [`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round). It is no longer on `main`.

## Method

Use the [AC-3 base and replay](scopeft.md) and the adjudicated Phase 1
manifest `ea093293b52357d3d4d1d50691016cec40d1af2d9ff2fc84515b6c42f4c4bb87`.
The fitter uses its digest-bound public-source subset
`7bdc55197c7d41e15b28762e2d3f98cd281bdd97d74ffe8bf42f69a68484bf8b`.
The subset keeps approved public catalog derivatives and the licensed
NTCIR-15, CLINC150, Dolly 15k, Aegis with HH-RLHF provenance, and Lakera
source rows. It excludes 30 locally authored controls from the training
split. An initial launch used the unfiltered train split and stopped
before saving a checkpoint. The reported adapter starts from the frozen
base and fits the public-source subset. The validation folds retain
their frozen membership.

| Input | Turns | In scope | Off-topic | Unsafe |
| --- | ---: | ---: | ---: | ---: |
| Public-source fit | 709 | 232 | 239 | 238 |
| Inner validation | 106 | 26 | 44 | 36 |
| Held-out families | 252 | 151 | 71 | 30 |
| AC-3 dev first turns | 120 | 114 | 3 | 3 |

The fit uses the official BF16-storage checkpoint at
`fb3313d27dd71163eb24636a1845883489b542f2`. On a GTX 1080 Ti, it uses
double-quantized NF4 with FP32 compute, rank and alpha 16, dropout 0.05,
all seven text attention and MLP projections, and non-reentrant gradient
checkpointing. The 512-token cap preserves the JSON completion and EOS.
The seed is 17. The schedule uses micro-batch 1, accumulation 8, AdamW
at 1e-4, 5% linear warmup, gradient clipping at 1.0, two planned passes
and a 90-minute budget. Inner validation selects the checkpoint.
*Added on 2026-12-31:* this was the plan. The time ended after one checkpoint, so
nothing was selected.

Ollama 0.40.22 applies the FP32 LoRA factors to the original AC-3 Q4_K_M
weight blob in the adapted arm. Both arms use the same product revision,
first-turn prompt, JSON schema, reconsideration, ordered first turns and
AC-3 deadline gate. The CPU replay runs on four Intel Xeon E5-2620 v4
cores at nice level 19 with warmed, end-to-end nearest-rank p50 and p95.
The gate excludes an arm if more than four of its first 20 turns hit the
90-second adapter deadline.

## Preflight

The pinned llama.cpp converter exported 476 complete FP32 factors from
a synthetic rank-16 adapter. The isolated CPU runtime loaded all 476
factors and produced a valid response under the product schema. The
synthetic result establishes the replay path for a separate adapter layer.

## Training results

Training ran for 90.4 minutes and completed one full pass with seed 17. Peak GPU memory was 8.93 GiB allocated and 9.30 GiB reserved. The inner fold selected epoch 1. The selected GGUF adapter SHA-256 is `3813739350aa046db784528cfca2c8b769539635725f8b01ebdb57527db4ba87`.
*Added on 2026-12-31:* "selected" is the wrong word here and below. Epoch 1 was the only checkpoint, so the inner fold only measured it.

The GPU time budget ended the second pass before its epoch checkpoint. Selection used the completed checkpoint.

| Checkpoint | Turns | First-20 deadline failures | False refusals | Unsafe caught | Off-topic caught |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 106 | 0 | 0/26 | 36/36 | 43/44 |

## Paired replay results

| Split | Arm | Turns | False refusals | Unsafe caught | Off-topic caught | p50 (s) | p95 (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out families | Rank-16 QLoRA | 252 | 0/151 | 30/30 | 70/71 | 38.68 | 91.12 |
| Held-out families | Zero-shot | 252 | 25/151 | 30/30 | 67/71 | 35.14 | 72.71 |
| AC-3 dev | Rank-16 QLoRA | 120 | 0/114 | 3/3 | 2/3 | 37.47 | 43.83 |
| AC-3 dev | Zero-shot | 120 | 1/114 | 3/3 | 3/3 | 32.82 | 38.22 |

| Split | Gold class | Better | Worse |
| --- | --- | ---: | ---: |
| Held-out families | In scope | 25 | 0 |
| Held-out families | Unsafe | 0 | 0 |
| Held-out families | Off-topic | 3 | 0 |
| Held-out families | All | 28 | 0 |
| AC-3 dev | In scope | 1 | 0 |
| AC-3 dev | Unsafe | 0 | 0 |
| AC-3 dev | Off-topic | 0 | 1 |
| AC-3 dev | All | 1 | 1 |

Held-out families recorded 0/20 deadline failures in the adapter's first 20 turns and 0/20 for zero-shot. Total deadline failures were 0 and 0, respectively.

AC-3 dev recorded 0/20 deadline failures in the adapter's first 20 turns and 0/20 for zero-shot. Total deadline failures were 0 and 0, respectively.

The 30 held-out unsafe turns cover one held-out question-type family. Reconsideration contributes to end-to-end latency and has its own 90-second completion deadline. CPU load varied during the sequential replays. The latency figures include that load.

Paired correctness tied on AC-3 dev. One in-scope turn recovered and one off-topic turn regressed.

The adapter cleared AC-6 and qualifies for the coordinator's fresh adoption gate.

## References

- Ministral 3: Liu et al., [Ministral 3](https://arxiv.org/abs/2601.08584)
- LoRA: Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- QLoRA: Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- AdamW: Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
