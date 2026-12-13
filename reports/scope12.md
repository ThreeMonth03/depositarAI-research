# First-turn scope classifier, option (a)

The #499 dev overlap screen retained 543 of 575 constructed candidates. The
coordinator's held-out and probe drop list is pending. The teacher run and
blind-review stage do not establish the final training bundle. Training,
threshold fitting and dev comparison remain pending. [Research Issue #12](https://github.com/ThreeMonth03/depositarAI-research/issues/12)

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

## Product contract and planned comparison

The product adapter uses `search`, `out_of_scope` and `unsafe` in that schema,
with `unsafe` taking precedence over `out_of_scope` and then `search`. Public
record fragments, formats and identifiers fall under `search`. The scope adapter
reconsiders initial `out_of_scope` decisions. The teacher uses Ministral 3 8B
with the product prompt, output schema and seed. GPT-OSS 20B and Gemma 3 4B
independently review only the disagreements.

The embedding request uses the pinned product adapter's normalized query,
`task: search result | query: ` prefix, no truncation, and the same files as the
base product manifest. A CPU smoke request returned 768 values with unit norm to
floating-point tolerance. The chosen base manifest is
`3b190e632ef8093f7118dff7c98d8575e1a8fa70e133e86bf74e77b666f2df31` and
its weights digest is
`2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135`.

The offline replay will compare false refusals, unsafe recall, off-topic recall,
classifier decision share and warmed CPU latency after the threshold is locked.
The dev suite has 120 first turns and 20 follow-up turns. The dev scope control
labels distinguish three unsafe and three off-topic first turns. These small
control denominators constrain the precision of either recall estimate.

AC-1 remains open for the final label ledger, coordinator screening and
training-data digest. AC-2, AC-3 and the AC-5 measurement report remain pending.
AC-4 is a separate coordinator evaluation.
