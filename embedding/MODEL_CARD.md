# C1 model card

This is the model of the first round. The final model of the second round, r07, has
[its own card](bv5/MODEL_CARD.md).

## Base model and licence

C1 adapts Google DeepMind's 270M text encoder from
[EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2). The upstream
weights are Apache-2.0. See the [data card](DATA_CARD.md) for the separate
source terms.

| Artifact | SHA-256 |
| --- | --- |
| EmbeddingGemma 2 FP32 training base | `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79` |
| A, unchanged base for Q8_0 comparison | `2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135` |
| C1, selected epoch-1 FP32 weights | `ef147044a9e14ba906f2fd21e09860b5edce469825f3adc9b545474565d6b1bc` |
| C1, Q8_0 GGUF evaluation and product candidate | `6d0616c670b26201d9657267222a52a4abb09bad03f2c83d7e1ee080b84431f9` |

## Training recipe and hyperparameters

The data construction and negative mining are an in-house method. The
training objective uses the softmax contrastive form of van den Oord et al.'s
[InfoNCE](https://arxiv.org/abs/1807.03748). C1 applies it to supervised
query–document pairs with shared-encoder normalized vectors, scale-20 dot
products and query-to-document cross-entropy. Candidates are other batch
positives and mined negatives, deduplicated by document ID. Other known
positive targets for an identical query within the batch are masked to avoid
false negatives. It uses catalog matches as supervision in place of temporal
prediction.

C1 follows Gao et al.'s [GradCache](https://arxiv.org/abs/2101.06983) by
caching embedding gradients from the full effective batch and recomputing
micro-batches with restored RNG state. The implementation uses one shared
encoder, different query and document token caps, and a pooled, masked
candidate matrix. The effective batch is 64 with micro-batches of 4 to fit
the GPU while retaining cross-micro-batch negatives.
[Loss and loop](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/train.py) · [Gradient cache](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/grad_cache.py)

PyTorch AdamW applies decoupled weight decay to the FP32 text weights
on B-v4. The training loop disables foreach updates and uses a peak learning
rate of 0.00002, weight decay 0.01, linear decay after 15 warmup steps, and
seed 499. [Loshchilov and Hutter, *Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101)
· [Optimizer and schedule](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/train.py)

The run used 48 query tokens and 192 document tokens, with 284 steps over
two epochs. C1 is the first epoch. The fixed training-loss probe used
64 four-pair batches sampled from B-v4 and scored before training and
after each epoch. The probe loss went from 0.16003 to 0.01004 at C1. The
epoch-1 checkpoint was selected on dev before the sealed run because it
had the higher nDCG@10 and anchor@10. The training and probe source was
`5b0939d`. [Training config](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/phase2b.toml) · [Run and selection evidence](../reports/phase-2b.md)

## Hardware and time

One 11 GB GTX 1080 Ti ran FP32 training, approximately 17 minutes per
epoch and 6,674 MiB peak reserved GPU memory.
[Phase 2b training report](../reports/phase-2b.md)

## Data card

[Arm B-v4](DATA_CARD.md) describes the exact 9,030-pair training input and its
SHA-256.

## Evaluation

The [evaluation report](../reports/c1-evaluation.md) compares C1 with A on
frozen, paired vector retrieval and serving checks. The research dev gate
passed. The historical sealed anchor@10 tied at 67/75. Product adoption
remains open under [#698](https://github.com/ThreeMonth03/depositarAI/issues/698)
and the graded gate in [#821](https://github.com/ThreeMonth03/depositarAI/issues/821).

## Limits and failure cases

*Added on 2026-12-22 for [#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26):* nDCG@10 on the #499 dev set chose the epoch and
also reported the gain of +5.65 points. With whole families of questions
resampled, its interval is +0.35 to +11.26. The held-out check used another
metric, anchor@10, and tied, so it neither confirms nor refutes this gain. There
was one fit with one seed, and only two recipes were ever tried. Language models
wrote the questions and graded the results. No person has graded anything.
[Details](../reports/c1-evaluation.md#correction-2026-12-22)


The held-out anchor tie did not confirm the dev anchor gain. The cross-language
dev subset is small. Product analysis found that 35% of training documents
exceeded the 192-token cap, while 87% of serving inputs did. The effect of
this mismatch and the effect of catalog vector gains on the final hybrid
and reranked results remain unresolved.
[Product truncation analysis](https://github.com/ThreeMonth03/depositarAI/issues/698#issuecomment-7690341529)

## Serving footprint and latency

C1 emits 768-dimensional vectors and uses the same prompts as A. The
product candidate uses a 309,853,920-byte Q8_0 GGUF. CPU query encoding
measured 73.5 ms p50, 106.1 ms p95 and 463.3 MiB peak RSS on the common
eight-thread runtime. The full encoder sample peaked at 644.0 MiB RSS.
An installed index size for C1 was not reported.
[Product artifact pin](https://github.com/ThreeMonth03/depositarAI/blob/11dd43d1/deploy/models/ollama/embeddinggemma-2/270m-q8-c1.json)
· [CPU comparison](../reports/phase-2-final.md)
