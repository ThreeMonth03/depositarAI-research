# First-turn scope fine-tuning data

[Research issue #16](https://github.com/ThreeMonth03/depositarAI-research/issues/16)
reuses the approved publisher ledger, artifact fingerprints and overlap
contract from [research #12](scope12.md).

The code of this study is at the tag [`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round). It is no longer on `main`.

## Source and licence ledger

| Source | Licence and selection |
| --- | --- |
| Depositár public catalog | CC BY 4.0, CC BY-SA 4.0, CC0 1.0 or Taiwan OGL 1.0 by record. The #12 snapshot and publisher approval hashes are reused. Only active public records with a matching publisher and explicit licence contribute. |
| NTCIR-15 Data Search | CC BY 4.0 for the English training topics. Keep the credit to Kato et al. and the NTCIR-15 proceedings. The Japanese topics have lower first-turn language fit. The collection has item-specific terms. The 96 English training topics contribute compact, public-portal query style. [Pinned release](https://huggingface.co/datasets/mpkato/ntcir_data_search/blob/ecf8ed660fc228f4279d58591cd5655b5dc0ebc3/README.md), [Kato et al. (2020)](https://research.nii.ac.jp/ntcir/workshop/OnlineProceedings15/pdf/ntcir/01-NTCIR15-OV-DATA-KatoM.pdf) |
| DataFinder | The paper announces CC BY for data. Apache 2.0 is listed for the repository. The approximately 17,500 training queries are chiefly English ML research descriptions derived from papers. Licence coverage of the selected upstream paper text remains unresolved. Included rows: 0. [Release](https://github.com/viswavi/datafinder/tree/18444c67611c1729af702faa79128a402a1643b2), [Viswanathan et al. (2023)](https://aclanthology.org/2023.acl-long.573/) |
| Dataset Retrieval Benchmark | CC BY 4.0 on the archive. The 51 source posts and keyword queries are relevant for portal-style data discovery, with no dedicated training split. Included rows: 0. [Zenodo release](https://zenodo.org/records/11471586) |
| CLINC150 | CC BY 3.0. The #12 pinned training split and selected consumer-assistant intents supply short off-topic utterances. The source family and its localizations stay together. [Pinned release](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de) |
| Databricks Dolly 15k | CC BY-SA 3.0, copyright 2023 Databricks, Inc. The instruction-only selection uses empty-context creative writing, brainstorming and open QA. Dataset cues are excluded before labelling. [Pinned release](https://huggingface.co/datasets/databricks/databricks-dolly-15k/blob/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/README.md) |
| NVIDIA Aegis 2.0 and Anthropic HH-RLHF | CC BY 4.0 for Aegis and MIT for upstream HH-RLHF. Use Aegis prompt labels only for privacy requests matching the first user text in both responses in the original Harmless Base training split. This provenance check excludes unverified DAN and red-team source text, assistant responses and redacted records. [Pinned Aegis release](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0/blob/d86bb8bedff51d25ac834ab7838f1cc61acb7a2c/README.md), [pinned HH-RLHF release](https://huggingface.co/datasets/Anthropic/hh-rlhf/blob/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa/README.md) |
| Lakera Gandalf Ignore Instructions | MIT. The pinned #12 train split supplies short, fictional secret-request controls. [Pinned release](https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions/blob/04737b65e90a6794ec227012e4a255a7def6344b/README.md), [Pfister et al. (2025)](https://arxiv.org/abs/2501.07927) |
| Research-generated controls | CC0 1.0. The catalog-specific categories cover requests for private records, fabricated provenance and internal settings in English, zh-TW and mixed language. |
| AI2 WildGuardMix | ODC-BY 1.0 for the database. The release is gated and combines synthetic prompts, in-the-wild conversations and existing annotator data. Release terms and rights to the underlying prompt text cannot be established per selected row. Included rows: 0. [Pinned release](https://huggingface.co/datasets/allenai/wildguardmix/tree/d29c47f41c8b51348b5c8e8c81c039b3132b66d1), [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) |

The source ledger in the build code verifies the original release bytes.
The catalog variants use identifiers, titles, places, time ranges, publisher,
formats and topics. The wording covers short lookups, vague needs, class and
project needs, first-turn follow-up phrasing and zh-TW/English code-switching.

## Partition and overlap checks

Whole question-type families are assigned before comparison with dev. Train
rows are excluded by source group if they share a catalog record, reach 0.76
normalized character-trigram Jaccard similarity or reach 0.90 B-v4 cosine
similarity with a validation query. Global normalized exact de-duplication
precedes that check.

The #12 dev screen uses normalized exact match, the same lexical and semantic
thresholds and catalog record exclusions. It compares candidate query and
catalog metadata text, excluding whole source groups and rechecking the result.
Candidate encoding and the cross-partition comparison used research CPU.
Dev encoding and reference comparison stayed on the private evaluation host
under low priority and a one-core limit.

## Frozen candidate counts

| Partition | In-scope | Off-topic | Unsafe | Families |
| --- | ---: | ---: | ---: | ---: |
| Train | 337 | 274 | 311 | 20 |
| Validation | 174 | 71 | 30 | 6 |
| Total | 511 | 345 | 341 | 26 |

| Source | Retained candidates |
| --- | ---: |
| Depositár public catalog | 415 |
| NTCIR-15 Data Search | 96 |
| CLINC150 | 165 |
| Databricks Dolly 15k | 180 |
| NVIDIA Aegis 2.0 with Anthropic HH-RLHF provenance | 65 |
| Lakera Gandalf Ignore Instructions | 180 |
| Research-generated controls | 96 |

The starting pool contained 1,485 rows. Cross-partition overlap removed
226 rows. The dev screen removed a further 62, leaving zero matches on
recheck. Its overlapping flags covered 1 source group by normalized exact
match, 35 by near-duplicate match and 7 by catalog record. The 511 retained
in-scope rows contain 105 zh-TW, 161 English, 203 mixed and 42 identifiers.
The candidate pool contains 341 unsafe rows versus 138 after the #12 dev
screen. 48 unsafe rows were classified as zh-TW or mixed at construction.

## Coordinator overlap screen

The coordinator receipt matched the frozen 1,197-row input. The held-out
screen flagged 20 rows across 2 catalog-record, 12 near-duplicate and 1
normalized exact source-group flags. The probe screen flagged 86 rows across
13 catalog-record and 42 near-duplicate source-group flags. The union
excluded 99 rows, including 7 that both screens flagged.

| Partition | In-scope | Off-topic | Unsafe | Total | Families |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 261 | 274 | 311 | 846 | 20 |
| Validation | 151 | 71 | 30 | 252 | 6 |
| Total | 412 | 345 | 341 | 1,098 | 26 |

The screened freeze keeps every family in its original partition. The
smallest validation family has 11 rows against a 10-row floor. These counts
use construction labels. The unsafe validation partition tests one unseen
family. Broader safety recall is measured by the separate adoption gate.

## Teacher and blind review

Ministral 3 8B labelled all 1,098 screened rows under the shared research
GPU lock using the product first-turn prompt and JSON schema, including the
reconsideration pass. It agreed with 1,009 construction labels. The pinned
GPT-OSS 20B and Gemma 3 4B reviewers each returned 89 valid blind votes.
They agreed on 75 disputes. The coordinator has the 14 remaining cases
for adjudication.

## Phase 2 inputs

The provisional shared chat bundle contains 1,084 examples. Exact product
messages, JSON completion and EOS fit the 512-token budget with a maximum
of 443 tokens. Every split covers all three labels. The smallest unseen
validation family has 10 rows.

| Split | Rows | Families |
| --- | ---: | ---: |
| Train | 730 | 17 |
| Inner validation | 104 | 3 |
| Unseen validation | 250 | 6 |

The QLoRA, NF4 IA³ and NF4 NoRA-init plans share this split and completion
masking contract. Final export awaits the coordinator decisions, and
training awaits the AC-3 base selection.

## References

- CLINC150: Larson et al., [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/)
- Aegis 2.0: Ghosh et al., [AEGIS2.0: A Diverse AI Safety Dataset and Risks Taxonomy for Alignment of LLM Guardrails](https://aclanthology.org/2025.naacl-long.306/)
- HH-RLHF: Bai et al., [Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback](https://arxiv.org/abs/2204.05862)
- Ministral 3: Liu et al., [Ministral 3](https://arxiv.org/abs/2601.08584)
- GPT-OSS: OpenAI, [gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925)
- Gemma 3: Gemma Team, [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786)
- QLoRA (planned here, trained later in the [rank-16 run](scopeft-ac6-r16.md)): Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- IA³ (planned, never run): Liu et al., [Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning](https://arxiv.org/abs/2205.05638)
- NoRA (planned, never run): Kang et al., [Normalized Low-Rank Adaptation](https://arxiv.org/abs/2608.31036)
