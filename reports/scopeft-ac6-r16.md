# Rank-16 QLoRA for first-turn scope classification

[Research issue #16](https://github.com/ThreeMonth03/depositarAI-research/issues/16)
compares a trained Ministral 3 8B adapter with the same zero-shot base.
This draft records the method and completed preflight. Training and paired
replay results are pending.

## Method

Use the [AC-3 base and replay](scopeft.md) and the adjudicated Phase 1
manifest `ea093293b52357d3d4d1d50691016cec40d1af2d9ff2fc84515b6c42f4c4bb87`.
The fitter uses its digest-bound public-source subset
`7bdc55197c7d41e15b28762e2d3f98cd281bdd97d74ffe8bf42f69a68484bf8b`.
The subset keeps approved public catalog derivatives and the licensed
NTCIR-15, CLINC150, Dolly 15k, Aegis with HH-RLHF provenance, and Lakera
source rows. It excludes 30 locally authored controls from the training
split. The validation folds retain their frozen membership.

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
