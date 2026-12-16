# First-turn scope r16 model card

## Base model and licence

The base is Mistral AI's Apache-2.0 Ministral 3 8B Instruct 2512, loaded
from the [official BF16 storage snapshot](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2)
at revision `fb3313d27dd71163eb24636a1845883489b542f2`. The training
backbone uses the text weights. The serving comparison uses the same
unmodified Q4_K_M base for both arms.

| Artifact | SHA-256 |
| --- | --- |
| AC-3 Q4_K_M base manifest | `1922accd5827ebe6829e536369195db25eaf664528dc66206d646ea3bb386b71` |
| Epoch-1 LoRA adapter exported as GGUF for AC-6 | `3813739350aa046db784528cfca2c8b769539635725f8b01ebdb57527db4ba87` |
| Final merged serving export | pending (#16 AC-7/AC-8) |

## Training recipe and hyperparameters

Following Hu et al.'s [LoRA](https://arxiv.org/abs/2106.09685), train
low-rank updates over frozen weights. Following Dettmers et al.'s
[QLoRA](https://arxiv.org/abs/2305.14314), backpropagate through a
double-quantized NF4 backbone into those adapters. This run covers all
seven text attention and MLP projections with rank 16, alpha 16 and
dropout 0.05. It uses FP32 compute for Pascal and standard FP32
AdamW under the observed memory budget. It uses eager attention and
non-reentrant gradient checkpointing.

The in-house supervised task predicts only the product decision JSON
and EOS using causal cross-entropy and masking the input prompts.
Use the [709-row public-source fit](DATA_CARD.md), 512 tokens,
micro-batch 1, accumulation 8, learning rate 0.0001, 5% linear warmup
with linear decay, gradient clipping at 1.0, and seed 17. Training
planned two epochs with a 90-minute limit. It saved epoch 1, and the
budget stopped the second pass before its checkpoint. The 106-turn inner
validation fold selected the completed checkpoint, with 0/26 false
refusals, 36/36 unsafe and 43/44 off-topic controls caught.
[Fit and parameters](https://github.com/ThreeMonth03/depositarAI-research/blob/58da761697ff296a302630c33a243d0f314c617b/scopeft/fit.py)
· [Adapter implementation](https://github.com/ThreeMonth03/depositarAI-research/blob/58da761697ff296a302630c33a243d0f314c617b/scopeft/adapter.py)
· [AC-6 aggregate](https://github.com/ThreeMonth03/depositarAI-research/blob/58da761697ff296a302630c33a243d0f314c617b/reports/scopeft-ac6-r16.md)

## Hardware and time

One GTX 1080 Ti (11 GiB, Pascal). The fit took 90.4 minutes with
8.93 GiB peak allocated and 9.30 GiB peak reserved by PyTorch.
[AC-6 training results](https://github.com/ThreeMonth03/depositarAI-research/issues/16#issuecomment-7742357966)

## Data card

[The first-turn scope data card](DATA_CARD.md) binds the fit and validation
folds to the screened Phase 1 bundle.

## Evaluation

The [evaluation report](../reports/scopeft-r16-evaluation.md) compares
the exact Q4_K_M base with and without the adapter on paired validation
families and #499 dev first turns. AC-6 qualified the candidate to
proceed to the coordinator's fresh and served checks. Those gates are
pending (#16 AC-7/AC-8).

## Limits and failure cases

The tuned arm regressed on one off-topic dev turn and recovered one
in-scope turn. The dev suite had only three unsafe controls. Validation
covered one unseen unsafe family. CPU replay kept the original base
plus a separate adapter, so its timing and decisions do not establish
the behaviour of a merged, quantized production export.

## Serving footprint and latency

AC-6 adds FP32 LoRA factors as a GGUF adapter to the pinned Q4_K_M base
in Ollama 0.40.22. On the warmed four-core CPU replay, #499 dev p50/p95
was 37.47/43.83 s for the candidate and 32.82/38.22 s for the zero-shot
base. These include the first-turn scope adapter and reconsideration.
Comparative serving VRAM, footprint, decision agreement and warmed
production latency are pending (#16 AC-7/AC-8).
[AC-6 replay](https://github.com/ThreeMonth03/depositarAI-research/blob/58da761697ff296a302630c33a243d0f314c617b/reports/scopeft-ac6-r16.md)
