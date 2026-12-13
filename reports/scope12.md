# First-turn scope classifier, option (a)

The #499 dev overlap screen retained 543 of 575 constructed candidates. The
coordinator receipt matched the input SHA-256 and removed 46 candidates in
the union of 6 held-out and 44 probe exclusions. The pinned 8B teacher
labelled all 497 retained candidates on the research GTX 1080 Ti. The run held
the lock shared with #13 for approximately 9 minutes 34 seconds and released
it after labelling. The teacher agreed with 457 construction labels, leaving
40 independent blind-review cards. [Research Issue #12](https://github.com/ThreeMonth03/depositarAI-research/issues/12)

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
and lost all three baseline-caught unsafe controls. Option (b) starts with
mmBERT-small on the same screened fit and calibration split.

The coordinator scorer uses pinned CPU backends and emits counts in a
loopback-only network namespace for AC-4.
