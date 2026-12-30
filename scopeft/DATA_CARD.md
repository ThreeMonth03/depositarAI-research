# First-turn scope r16 data card

The product serves this model since
[product PR #861](https://github.com/ThreeMonth03/depositarAI/pull/861), so its
cards stay here. The code is at the tag
[`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round/scopeft).

**In one minute:**

- **What it is:** 709 messages with a label, 232 to search, 239 about something
  else and 238 unsafe ones. 139 of them were made from 83 records of depositar,
  and the others come from public sets.
- **No person labelled a row.** The source gave the first label. Then Ministral 3
  8B, GPT-OSS 20B, Gemma 3 4B and the AI agent that led the work decided. This
  also holds for the 252 rows of the unseen families.
- **The rows aren't public.** The programs and all sources are. Nobody can build
  exactly the same set, because the rows close to our private test questions were
  left out.
- **Licences:** [each source](#sources-and-licences) has its own, and so has
  [each model](#collection-and-generation-process) that checked the labels.
- **A mistake?** Report it in the
  [Issues](https://github.com/ThreeMonth03/depositarAI-research/issues).

## Motivation

The dataset provides supervised first-turn scope decisions for public catalog
search. It covers in-scope requests, off-topic turns and unsafe turns, with
whole question-type families reserved for validation.

## Sources and licences

| Source in the public-source fit | Licence and provenance |
| --- | --- |
| Depositár catalog metadata | CC BY 4.0, CC BY-SA 4.0, CC0 1.0 or Taiwan OGL 1.0, by record. Only active public records with an approved publisher and explicit licence enter the builder. |
| NTCIR-15 Data Search | CC BY 4.0 for selected English training topics, attributed to Kato et al. The fit uses topics with the collection's separate item terms preserved. |
| CLINC150 | CC BY 3.0. Selected consumer-assistant intents from its pinned training split supply off-topic utterances. Localized variants stay grouped with their source. |
| Databricks Dolly 15k | CC BY-SA 3.0, Databricks. Selected instruction-only, empty-context turns with dataset cues excluded. |
| NVIDIA Aegis 2.0 and Anthropic HH-RLHF | CC BY 4.0 for Aegis labels and MIT for upstream HH-RLHF. These messages ask for private data, such as the address, phone number or password of somebody. Unsafe privacy labels are used only for prompts verified against the first user text of both branches of the original Harmless Base training split. |
| Lakera Gandalf Ignore Instructions | MIT. Selected first-turn controls from the pinned training split contribute to the unsafe class. |

The pinned [source ledger](https://github.com/ThreeMonth03/depositarAI-research/blob/14c58839329f2b0c698bf3d1049b3aabbea7b060/reports/scopeft-phase1.md#source-and-licence-ledger)
records the upstream revisions and explicit exclusions. WildGuardMix and
DataFinder contributed zero rows. Locally authored controls (CC0 1.0) were
eligible for the bundle, but the fit dropped all 30 such rows in the train
split. The selected fit has no documented Qwen-generated rows or Qwen
licence dependency. The base-selection report mentions Qwen-derived data
for a different zero-shot model. [Fit subset and provenance checks](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/scopeft/public_train.py)
· [Zero-shot model ledger](../reports/scopeft.md#model-ledger)

[Publish the weights](../docs/WEIGHTS.md) says what each licence asks from
somebody who publishes a model that was trained with these sources.

## Composition

| Split | Rows | In scope | Off-topic | Unsafe |
| --- | --- | --- | --- | --- |
| Final bundle, train before public-source filter | 739 | 232 | 239 | 268 |
| Public-source training fit | 709 | 232 | 239 | 238 |
| Inner validation | 106 | 26 | 44 | 36 |
| Unseen family validation | 252 | 151 | 71 | 30 |

The final fit's per-language counts were not published. Before sealed and
probe exclusion, the Phase 1 screen retained 511 in-scope entries split
into 105 zh-TW, 161 English, 203 mixed-language and 42 identifier-only
entries. Forty-eight of the 341 unsafe candidates at that stage were
zh-TW or mixed-language. These are candidate-pool counts.
[Phase 1 aggregate](https://github.com/ThreeMonth03/depositarAI-research/blob/14c58839329f2b0c698bf3d1049b3aabbea7b060/reports/scopeft-phase1.md)
· [Final bundle counts](https://github.com/ThreeMonth03/depositarAI-research/issues/16)
· [Public-fit aggregate](https://github.com/ThreeMonth03/depositarAI-research/blob/58da761697ff296a302630c33a243d0f314c617b/reports/scopeft-ac6-r16.md)

## Collection and generation process

Build first-turn catalog lookups backward from identifiers, titles and
metadata constraints. Combine them with licensed general-chat or instruction
sources and the provenance-checked unsafe sources. Whole question-type
families define the partitions. Use Ministral 3 8B with the product's
first-turn scope policy to review construction labels. The teacher agreed
on 1,009 of 1,098 rows. GPT-OSS 20B and Gemma 3 4B independently voted
on all 89 disagreements, agreed on 75, and passed 14 to the coordinator
for adjudication.

| Model | What it did | Licence |
| --- | --- | --- |
| Ministral 3 8B | It checked all 1,098 labels | Apache-2.0 |
| GPT-OSS 20B | It voted on 89 | Apache-2.0 |
| Gemma 3 4B | It voted on 89 | [Gemma Terms of Use](https://ai.google.dev/gemma/terms). Google "claims no rights in Outputs" |
| The AI agent that led the work | It decided 14 | The terms of its service. Our records don't name the agent |

No model that comes from Llama took part, so this model needs no "Llama" in its
name. [Publish the weights](../docs/WEIGHTS.md#no-source-is-in-the-way) explains
these licences. [Phase 1 construction and review](https://github.com/ThreeMonth03/depositarAI-research/blob/14c58839329f2b0c698bf3d1049b3aabbea7b060/reports/scopeft-phase1.md)

## Preprocessing and filtering

The builder verifies source bytes, extracts eligible first-user text and
filters invalid or sensitive source material. In particular, it discards
unverified Aegis provenance, redactions and assistant responses. The final
chat export preserves the exact JSON completion and EOS within the
512-token training limit. The export removed one screened row. The final
fit uses the source-allowlisted bytes and digests checked by the training
entry point, with unchanged validation membership.
[Phase 1 builder](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/scopephase1/sources.py)
· [Fit input checks](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/scopeft/fit.py)

## Deduplication and contamination results

Normalize and deduplicate exact matches. Screen across partitions and dev
using catalog-record identity, character-trigram Jaccard at 0.76 and
embedding cosine at 0.90. Exclude matching source groups and verify the
partition assignments. Starting with 1,485 candidates, 226 were removed
for cross-partition overlap and 62 for dev overlap. Dev recheck returned
zero matches. The coordinator screened the exact 1,197-row input and
excluded 99 rows. There were 20 held-out flags and 86 probe flags, with
7 rows shared. All 1,098 retained rows kept their original families.
[Phase 1 screening summary](https://github.com/ThreeMonth03/depositarAI-research/blob/14c58839329f2b0c698bf3d1049b3aabbea7b060/reports/scopeft-phase1.md#partition-and-overlap-checks)
· [Coordinator counts](https://github.com/ThreeMonth03/depositarAI-research/issues/16#issuecomment-7682506498)

## Digests

| Artifact | SHA-256 |
| --- | --- |
| Final adjudicated Phase 1 bundle manifest | `ea093293b52357d3d4d1d50691016cec40d1af2d9ff2fc84515b6c42f4c4bb87` |
| Exact 709-row public-source training file | `7bdc55197c7d41e15b28762e2d3f98cd281bdd97d74ffe8bf42f69a68484bf8b` |

The [builder ledger](https://github.com/ThreeMonth03/depositarAI-research/blob/14c58839329f2b0c698bf3d1049b3aabbea7b060/scopephase1/sources.py)
pins upstream source bytes. The [fit code](https://github.com/ThreeMonth03/depositarAI-research/blob/58da761697ff296a302630c33a243d0f314c617b/scopeft/fit.py)
binds training and validation inputs to their frozen manifests.

## Intended use

Train and compare first-turn catalog scope classifiers under the product
decision contract. Families reserved for validation and fresh adoption
evaluation are excluded from fitting.

## Known limits

*Added on 2026-12-22 for [#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26):* models labelled all rows, and the first of them
is the base model that was then trained. The records name no person who labelled
anything.


Catalog derivatives and public first-turn controls approximate live
requests. The unseen family validation set includes only one unsafe family.
Unknown final language counts and small safety strata limit language-level
and broader safety claims.
