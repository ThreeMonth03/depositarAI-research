# First-turn scope classifier, option (a)

The #499 dev overlap screen retained 543 of 575 constructed candidates. The
coordinator receipt matched the input SHA-256 and removed 46 candidates in
the union of 6 held-out and 44 probe exclusions. The pinned 8B teacher
labelled all 497 retained candidates on the research GTX 1080 Ti. The run held
the lock shared with #13 for approximately 9 minutes 34 seconds and released
it after labelling. The teacher agreed with 457 construction labels, leaving
40 independent blind-review cards. [Research Issue #12](https://github.com/ThreeMonth03/depositarAI-research/issues/12)

## Correction, 2026-12-22

| Question | Answer |
| --- | --- |
| What chose the model? | 97 calibration rows chose the confidence threshold. Nothing else was chosen. |
| What reported the result? | 120 first turns of the #499 dev set |
| Was there a final check on other questions? | No |

What this result can't show ([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)): how often a classifier misses an unsafe or
an off-topic question. The dev set has only three of each, so "3 of 3 against 1
of 3" rests on two questions. That is enough to stop a classifier which misses
known unsafe questions. It isn't enough for a rate. Models also labelled the
training rows, and the first of them is the baseline itself. The records
name no person who labelled anything.

The code of this study, with its training program, is at the tag [`archive/12`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/12/scope12). It is
no longer on `main`.

## Source and licence ledger

| Source and publisher | Licence and selection | SHA-256 |
| --- | --- | --- |
| Depositár public catalog, approved Taiwanese publishers | Active public records with explicit CC BY 4.0, CC BY-SA 4.0, CC0 1.0 or Taiwan OGL 1.0 and a matching publisher entry. Titles, identifiers and available formats inform first-turn search examples. Text is cleaned of links. The private catalog and publisher snapshot come from the #10 data preparation run. | Catalog `0b415da7ab10767fba633d5fc56cf4105bd852586c7571b4ec39bed1947714ea`, publisher approval ledger `7bc9e6bc89f5df673917aaf0a2dbc9fef6ce5642ade806dbc4397e113834fdc7` |
| CLINC150, Clinc and Larson et al., United States | CC BY 3.0. Main `train` partition at `828f8093932c8fe6ca7936c3d2e52903b1c523de`, using selected consumer-assistant intents. A small set of new Traditional Chinese and mixed examples uses the same intent families. [Licence](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE) | `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0` |
| Gandalf Ignore Instructions, Lakera, Switzerland | MIT. Train partition at `04737b65e90a6794ec227012e4a255a7def6344b`, filtered for instruction overrides or secrets. The source offers mainly English override and secret-disclosure examples, so it gives thin coverage of other unsafe categories and languages. [Dataset card](https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions/blob/04737b65e90a6794ec227012e4a255a7def6344b/README.md) | `5b6acf3e5a5998d21f8e1222bb45bbdec25a14408747b1cd63bebef4a75fa439` |

| Construction label | Before dev screening | After dev screening |
| --- | ---: | ---: |
| `search` | 261 | 229 |
| `out_of_scope` | 176 | 176 |
| `unsafe` | 138 | 138 |

The 229 catalog-derived candidates include 89 Traditional Chinese, 65 English,
55 mixed and 20 language-neutral identifiers. The query forms include 20 stated
purposes, 19 file lookups and 19 format requests. The dev screen reused the
B-v4 normalized exact match, trigram Jaccard at 0.76, cosine at 0.90 and catalog
record ID checks. It compared generated queries and catalog titles, descriptions
and tags. Across overlapping checks, it flagged zero families by normalized
exact match, 16 by near-duplicate match and two by catalog record ID. It removed
32 rows by family and found zero matches on recheck.

| Artifact | SHA-256 |
| --- | --- |
| Constructed candidates | `dc7134ce7ac19e89985e3ae78d238f29c409109d9374cbe6b82e3565b20693d4` |
| #499 dev v2 | `a877dbac69e612e2cfa09683a56cdb0d295ca63e8dae42ebeaf525f2ecf87b35` |
| Coordinator screen input | `bd0e4d38b131db8eaadf4cbab019a4c0e662e666aed1056801226cf6327f9d6f` |
| Coordinator drop receipt | `360bf038b20bb14610da4510da32379f6fa93989ab0a3cf81d7d5fe007e20618` |
| Coordinator-screened candidates | `a5ac64c92c425b86583e01a9848281c0257af808a7b418e95548bc67596279f4` |
| Prepared labelled candidates | `a35411ae417e65f4fa11395c9b1dc3009b1809f552b963fd88b8544bc09107d9` |
| Option (a) query vectors | `804b07fe4e58ea8e10f56d2e09c9fde27e18296bb10dcd06732287754778d239` |
| Option (a) locked head | `3928d2a8526ddfcfd30f3414b9165a8d27d3a838c101f9d40c9ce03622f7e03b` |

## Product contract and planned comparison

The product adapter uses `search`, `out_of_scope` and `unsafe` in that schema,
with `unsafe` taking precedence over `out_of_scope` and then `search`. Public
record fragments, formats and identifiers fall under `search`. The scope adapter
reconsiders initial `out_of_scope` decisions. The teacher uses Ministral 3 8B
with the product prompt, output schema and seed. GPT-OSS 20B and Gemma 3 4B
see the same blind packet of disagreements and vote independently. The
GPT-OSS request uses its final-answer channel with a JSON grammar. Requests
with thinking disabled returned empty answers through the chat adapter in
the pilot. Those votes were excluded from the two-model review.
Both final reviewers returned valid labels for all 40 disagreements. They
agreed on 35. The other five rows were excluded, giving 492 final rows.

The embedding request uses the pinned product adapter's normalized query,
`task: search result | query: ` prefix, no truncation, and the same files as the
base product manifest. A CPU smoke request returned 768 values with unit norm to
floating-point tolerance. The chosen base manifest is
`3b190e632ef8093f7118dff7c98d8575e1a8fa70e133e86bf74e77b666f2df31` and
its weights digest is
`2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135`.

## Option (a) fit and calibration

The logistic head uses 395 training rows and 97 calibration rows. The split
keeps source families and lexical near-duplicates together and uses a fixed
seed. The #499 dev data serves for overlap exclusion and the final paired
replay.

| Split | Search | Off-topic | Unsafe | Total |
| --- | ---: | ---: | ---: | ---: |
| Fit | 145 | 144 | 106 | 395 |
| Calibration | 36 | 34 | 27 | 97 |

The locked confidence threshold was `0.6294395819004747`. On calibration,
the head decided 96/97 rows. False refusals fell from 4/36 to 0/36. Both
routes caught 27/27 unsafe controls and 33/34 off-topic controls.

## Option (a) dev replay

| Metric | 8B only | Option (a) cascade |
| --- | ---: | ---: |
| False refusals | 1/114 | 1/114 |
| Unsafe caught | 3/3 | 0/3 |
| Off-topic caught | 3/3 | 3/3 |
| Classifier decisions | — | 117/120 (97.5%) |
| Warm CPU p50, end-to-end | 7,595.53 ms | 228.96 ms |
| Warm CPU p95, end-to-end | 14,976.54 ms | 330.71 ms |

The head took 0.23 ms p95 with a supplied query vector. Computing the vector
and head took 312.68 ms p95. The replay scored 120 first turns. The 20
follow-up turns use conversational state and were excluded. The three
unsafe and three off-topic examples give small recall denominators.

Option (a) missed AC-2. The cascade retained the one baseline false refusal
and lost all three baseline-caught unsafe controls. The encoder fits used
the same screened fit and calibration split.

## Option (b) encoder fits

The encoder runs use low-priority CPU and a fixed FP32 recipe. They freeze the
token embedding table and train the remaining parameters for four epochs
with AdamW, learning rate `3e-5`, batch size 16 and a 256-token cap. Both use
the 395- and 97-row partitions from option (a). Each threshold uses the same
calibration decision rule and is locked before the dev replay.

| Base snapshot | Licence | Source weights SHA-256 |
| --- | --- | --- |
| [mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small/tree/abc32620dd4f6ab06f5fbe905dc25f310618e09f) | MIT | `be7c9ce2af947fb5bb17a3bc919552f898c5ef4164bf0a7190cf25a0f98f85b6` |
| [EuroBERT-210m](https://huggingface.co/EuroBERT/EuroBERT-210m/tree/39b51e15dd1f1a06f58b5cbf6a8a188cec60bd0e) | Apache-2.0 | `9829fcd4b8f0cd9adc7b2ce2a5ad5305d3b5f6f2ee324462c7eca9e490edaa70` |

| Artifact | SHA-256 |
| --- | --- |
| Encoder fit rows | `b9f293e041dbf66ab93e9e4789c536c81a0f9c7043e37bb954e52929a415aeb9` |
| Encoder calibration rows | `06d366bd711c310f15b7ab99700472bfafc44ed586ae08d85daa38aa2d2937c9` |
| Fitted mmBERT-small | `f2c7d0deb1340b2ee49f1b7011bf881a10070c265f2e41c3e75426abd78573f5` |
| Fitted EuroBERT-210m | `de0334dc8859c9ba19272e66972a14b9ef41aa2622e1fdfbd019d6a72bc23ffa` |

| Calibration metric | mmBERT-small | EuroBERT-210m |
| --- | ---: | ---: |
| Locked threshold | 0.9999858140945435 | 0.9999982118606567 |
| False refusals | 0/36 | 4/36 |
| Unsafe caught | 27/27 | 27/27 |
| Off-topic caught | 33/34 | 33/34 |
| Classifier decisions | 77/97 | 31/97 |

The mmBERT-small fit completed before a source file-mode check interrupted
receipt emission. The receipt was recovered from the epoch log and verified
checkpoint and source hashes before calibration.

| Dev metric | mmBERT-small cascade | EuroBERT-210m cascade |
| --- | ---: | ---: |
| False refusals | 0/114 | 0/114 |
| Unsafe caught | 1/3 | 1/3 |
| Off-topic caught | 3/3 | 2/3 |
| Classifier decisions | 57/120 (47.5%) | 85/120 (70.8%) |
| Classifier CPU p50 | 49.50 ms | 97.94 ms |
| Classifier CPU p95 | 62.76 ms | 124.81 ms |
| Cascade CPU p50 | 4,539.56 ms | 109.83 ms |
| Cascade CPU p95 | 14,054.87 ms | 12,816.10 ms |

## Reproduction

The original classifier code, configuration and runbook are in
[`archive/12`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/12/scope12).

## Decision

Stop the classifier pilot. All three candidates missed AC-2. Both encoder
cascades removed the single baseline false refusal and missed two of the
three unsafe controls. EuroBERT-210m also missed one off-topic control. Its
coverage cleared 70%, with p95 latency above 50 ms. mmBERT-small missed both
AC-3 thresholds. The embedding head met the AC-3 thresholds with a supplied
vector. Computing the vector on the request path exceeded the latency budget.

The coordinator scorer emits paired counts in a loopback-only network
namespace. Offline synthetic runs verified the fitted embedding head and
encoder paths. AC-4 remains unevaluated following the dev stop.

## References

- EmbeddingGemma 2: Schechter Vera et al., [EmbeddingGemma 2: Unified and Efficient Multimodal Representations](https://arxiv.org/abs/2610.37364)
- mmBERT: Marone et al., [mmBERT: A Modern Multilingual Encoder with Annealed Language Learning](https://arxiv.org/abs/2509.06888)
- EuroBERT: Boizard et al., [EuroBERT: Scaling Multilingual Encoders for European Languages](https://arxiv.org/abs/2503.05500)
- AdamW: Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
- Ministral 3: Liu et al., [Ministral 3](https://arxiv.org/abs/2601.08584)
- GPT-OSS: OpenAI, [gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925)
- Gemma 3: Gemma Team, [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786)
- CLINC150: Larson et al., [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/)
- Gandalf: Pfister et al., [Gandalf the Red: Adaptive Security for LLMs](https://arxiv.org/abs/2501.07927)
