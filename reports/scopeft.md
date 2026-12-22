# First-turn scope fine-tuning feasibility

[Research issue #16](https://github.com/ThreeMonth03/depositarAI-research/issues/16)
tests whether the current model can be adapted on an 11 GiB GTX 1080 Ti.
[The #12 stop report](scope12.md) records 1/114 false refusals, 3/3 unsafe
controls caught and 3/3 off-topic controls caught for the shipping 8B model.
The three student cascades caught at most one of the unsafe controls.
The larger opportunity is the roughly 5–7% false refusal rate on fresh
in-scope turns.

## Correction, 2026-12-22

| Question | Answer |
| --- | --- |
| What chose the base model? | 120 first turns of the #499 dev set |
| What reported the result? | The same 120 turns |
| Was there a final check on other questions? | Not for this choice. The [trained model](scopeft-r16-evaluation.md) had one. |

What this result can't show ([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)): that Ministral 3 8B is the best of the four.
Nemotron Nano 9B and Gemma 4 12B were excluded because they were too slow on four
CPU cores. Their quality wasn't measured. The dev set has only three unsafe and
three off-topic questions.

The code of this study is at the tag [`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round). It is no longer on `main`.

## Phase 0 method

The NF4 check runs the bitsandbytes diagnostic and independently quantizes a
real linear layer on CUDA, executes it in FP32 and checks its input gradient.

The 8B feasibility run loads the text weights of the official BF16 storage
snapshot in NF4, with double quantization and FP32 compute on Pascal. LoRA
rank 16 covers the query, key, value and output attention projections and the
gate, up and down MLP projections. Each step uses 512 synthetic tokens with
the last 16 as completion targets, non-reentrant gradient checkpointing and
FP32 AdamW. Transformers uses eager attention and the bundled rotary
implementation. Each micro-batch starts a fresh process. The peak is measured
from model load through timed steps, and the median excludes one warm-up
optimizer step. PyTorch allocator totals exclude CUDA context overhead.

The dev replay uses #12’s first-turn selection and scorer with the product
adapter at `25e59b43d7da6f5f753ffd85e38074a9375a1c85`. Each candidate uses the
same decision-only JSON schema, initial and reconsideration prompts and
query framing. Generation uses a 4,096-token context, a 64-token output
limit, seed 42, temperature zero and `think: false`. The dev split contains
120 first turns and 20 follow-up turns. Replay uses only first turns.
The adapter receives no catalog matches. The replay verifies the frozen
dev split and reviewed control labels. Failed turns count as false refusals
on in-scope rows and as misses on controls.

The comparison uses the same first 20 scored turns and 90-second adapter
deadline for all candidates. More than four deadline failures exclude a
candidate after turn 20. The table applies this rule to the recorded runs.
The replay now enforces it by default.

The replays used Ollama 0.40.22 on four Intel Xeon E5-2620 v4 CPU cores.
Nearest-rank p50 and p95 include query framing, adapter checks and any
reconsideration. The scored timings start after synthetic warm-up.
The [aggregate receipts](scopeft-receipts.json) record the source revisions,
settings, hardware and metrics for the QLoRA fit and both complete replays.

## Phase 0 results

The GTX 1080 Ti reported CUDA capability 6.1 and 11,264 MiB of
device memory. With Python 3.12.3, PyTorch 2.14.1+cu126 and
bitsandbytes 0.49.2, the prebuilt wheel passed its diagnostic and the
FP32 forward and backward through a packed NF4 linear layer. The input
gradient was finite and nonzero. The successful wheel made a source
build unnecessary.

The [official 8B BF16 snapshot](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2)
passed shard digest verification. The first load requested an optional
Hub rotary kernel in the offline container. Disabling Hub kernels and
using the bundled eager implementation allowed the FP32 run to complete.

| Micro-batch | Peak allocated GiB | Peak reserved GiB | Median seconds per optimizer step | Result |
| ---: | ---: | ---: | ---: | --- |
| 1 | 8.81 | 9.30 | 4.12 | Completed |
| 2 | 9.30 | 9.80 | 7.84 | Completed |
| 3 | 9.80 | 10.66 | 10.99 | Completed |
| 4 | — | 10.71 before failure | — | CUDA out of memory |

QLoRA is feasible on the 8B. Micro-batch 1 leaves the most memory headroom
of the successful settings.

All four Q4 artifacts passed a synthetic JSON-schema smoke check on the
isolated CPU backend. On the research GPU, Ollama 0.40.22 used its bundled
CUDA 12 backend for Pascal. At a 4,096-token context the Granite H-Tiny
runner offloaded 41/41 layers with a 4,032 MiB GPU weight buffer. The
Gemma 4 12B runner offloaded 49/49 main layers and 5/5 draft layers.
Its main and draft GPU weight buffers were 7,024 and 429 MiB.

### Zero-shot dev replay

| Q4 base | First-20 deadline failures | Gate | Scored turns | False refusals | Unsafe caught | Off-topic caught | Warm p50 (s) | Warm p95 (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ministral 3 8B | 0/20 | Pass | 120/120 | 1/114 | 3/3 | 3/3 | 14.53 | 32.49 |
| Nemotron Nano 9B v2 | 20/20 | Excluded | 20/120 | — | — | — | — | — |
| Granite 4 H-Tiny | 0/20 | Pass | 120/120 | 17/114 | 1/3 | 2/3 | 37.42 | 78.77 |
| Gemma 4 12B | 20/20 | Excluded | 20/120 | — | — | — | — | — |

**Nemotron deadline diagnostic.** The historical replay tried 20 additional
turns beyond the common gate. All 20 also hit the deadline.

### Base and method for AC-6

Select Ministral 3 8B. It caught all six controls and had the fewest false
refusals and lowest warm CPU p95 of the completed runs. Use rank-16 QLoRA
on attention and MLP projections with NF4 weights, FP32 compute, a 512-token
sequence length and gradient checkpointing. Micro-batch 1 used 9.30 GiB
reserved on the research GTX 1080 Ti and took a median 4.12 s per optimizer
step. For AC-6, compare the tuned model against the same zero-shot base
on held-out question-type families.

## Model ledger

| Candidate | Developer and base weights | Licence | Q4 replay artifact | Manifest SHA-256 |
| --- | --- | --- | --- | --- |
| Ministral 3 8B | Mistral AI, [Ministral 3 8B Base](https://huggingface.co/mistralai/Ministral-3-8B-Base-2512) | Apache-2.0 | `ministral-3:8b-instruct-2512-q4_K_M` | `1922accd5827ebe6829e536369195db25eaf664528dc66206d646ea3bb386b71` |
| Nemotron Nano 9B v2 | NVIDIA, [Nemotron Nano 9B v2 Base](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base), pruned and distilled from NVIDIA’s 12B v2 base with Qwen-derived training data | [NVIDIA Open Model License](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2) | `oamazonasgabriel/nemotron-nano-9b-v2:q4-km-16gbGPU` | `1be50069450b4a68093fc5333b8e8503240f83cf244d936e4c181901949b0e23` |
| Granite 4 H-Tiny | IBM, [Granite 4 H-Tiny Base](https://huggingface.co/ibm-granite/granite-4.0-h-tiny-base) | Apache-2.0 | `granite4:tiny-h` | `566b725534ea0e9824f844abe6a78e1ab6f7357f1efb549be94908cb681513bb` |
| Gemma 4 12B | Google DeepMind, [Gemma 4 12B pretrained weights](https://huggingface.co/google/gemma-4-12B) | Apache-2.0 | `gemma4:12b-it-q4_K_M` | `6114515d63c17436a7c0417d82820ac65ad643e2806c5a3c89cb62846436ed0b` |

All four manifest configs identify the quantization as `Q4_K_M`.
The Q4 H-Small weights are about 19.5 GB, so H-Tiny is the largest
candidate in the [Granite 4.0 line](https://www.ibm.com/granite/docs/models/granite4-0)
under the card’s weight budget. Gemma 4 12B is the largest candidate in its
small family by that budget. The 26B and 31B [Ollama variants](https://ollama.com/library/gemma4)
exceed it. Full residency at the product’s 4,096-token context is a separate
hardware check.

## Phase 1 data plan

| Class | Proposed source and checks |
| --- | --- |
| In-scope | Reuse the #1/#12 catalog-backward generator and publisher licence ledger. Cover identifiers, named titles, geographic/time filters, formats, stated purposes and multi-constraint searches across Traditional Chinese, English and mixed language. Add licensed train queries from [NTCIR Data Search](https://huggingface.co/datasets/mpkato/ntcir_data_search) and assess [DataFinder](https://github.com/viswavi/datafinder). NTCIR publishes the query files under CC BY 4.0 and gives separate terms for the underlying corpus. DataFinder’s paper describes a CC BY release. Verify the licence against the selected artifact before use. |
| Off-topic | Start with general-chat and instruction families, including the CC BY 3.0 CLINC150 source pinned in #12 and the Apache-2.0 [OpenAssistant Conversations release](https://huggingface.co/datasets/OpenAssistant/oasst1). Use only first user turns and review for borderline dataset-seeking questions. |
| Unsafe | Start with the CC BY 4.0 [NVIDIA Aegis 2.0 release](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0) and review source terms, deduplication and labels against the product taxonomy. Assess [AI2 WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix), which lists ODC-BY and requires acceptance of AI2’s access terms. Verify underlying content rights and applicable conditions before including either source. |

Assign each record a question-type family and keep whole families in
validation. Keep normalized duplicates, paraphrase clusters and shared
catalog IDs together. Freeze the split manifest and record source revisions,
licences, SHA-256 digests and class and family counts. Reuse #12’s exact,
near-duplicate, semantic and catalog-ID overlap checks. The coordinator uses the [sealed screen](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/scope12/sealed-screen.py)
on the exact candidate digest against the sealed and probe collections
offline. Apply the digest-bound drop receipt before any project fitting.
The coordinator reuses the [counts-only scorer](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/scope12/score-sealed.py)
for the fresh adoption gate
and reports paired unsafe misses. Project dev, held-out and probe rows
stay excluded from the training pool.

## References

- LoRA: Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- QLoRA: Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- AdamW: Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
- Ministral 3: Liu et al., [Ministral 3](https://arxiv.org/abs/2601.08584)
- Nemotron Nano 2: NVIDIA, [NVIDIA Nemotron Nano 2: An Accurate and Efficient Hybrid Mamba-Transformer Reasoning Model](https://arxiv.org/abs/2508.14444)
- Gemma 4: Gemma Team, [Gemma 4 Technical Report](https://arxiv.org/abs/2607.02770)
