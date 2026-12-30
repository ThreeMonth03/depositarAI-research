# Data card: search texts and graded lists for the reranker

These are the public files of the [study with graded lists](reranker-lists.md). A model wrote 1,494
search texts for public records, a search found up to 20 records for each, and the same model
graded them. The card follows
[Datasheets for Datasets](https://arxiv.org/abs/1803.09010) (Gebru et al.).

## Files

They are in the [release `archive/51`](https://github.com/ThreeMonth03/depositarAI-research/releases/tag/archive/51).

| File | Rows | Size | SHA-256 |
| --- | ---: | ---: | --- |
| `reranker-lists.jsonl.gz` | 1,494 | 427 kB | `298bd813e7079eb001d3bd74c192631e10f41a6265d3c491a1dbe1c6ff9c99b0` |
| `reranker-verdicts.jsonl.gz` | 120 | 4 kB | `cc618a6c7509000b58f5c966b435d57e7f59b13770584f372dbfd06de3a62e12` |

**A list** has these fields:

| Field | Meaning |
| --- | --- |
| `id` | the record that the text was written for. It also names the list |
| `publisher` | for the Taiwanese portal, the publisher of this record, for the credit. Otherwise empty |
| `language`, `style`, `split` | `zh` or `en`; `keywords`, `need` or `question`; `train`, `choose` or `test` |
| `zh`, `en` | the search text in Chinese and in English. One is a translation of the other |
| `records` | the IDs of the results, in the order of the search |
| `grades` | one grade for each result: 2 supports the topic, 1 has a clear use for it, 0 neither |

**A verdict** names the `list`, the records `a` and `b`, the choice of the `teacher`, and what the judges
`claude` and `codex` said: `a`, `b`, `same` or `unsure`. In all 120 pairs, the untrained reranker had
chosen the other record than the teacher.

**No file has the text of a record.** The IDs lead to it:

| ID | Record |
| --- | --- |
| `taiwan/N` | `https://data.gov.tw/dataset/N` |
| `datacite/DOI` | `https://doi.org/DOI` |
| `datagov/ID` | the entry with this ID in the NTCIR collection |

## Composition

| Source | Records to search in | Lists | Records in lists |
| --- | ---: | ---: | ---: |
| Taiwan open-data portal | 48,066 | 744 | 10,371 |
| DataCite | 13,701 | 500 | 4,977 |
| Data.gov | 9,672 | 250 | 3,310 |
| **Together** | 71,439 | 1,494 | 18,658 |

| Language | Pairs | Grade 0 | Grade 1 | Grade 2 |
| --- | ---: | ---: | ---: | ---: |
| Chinese | 14,445 | 5,094 | 4,398 | 4,953 |
| English | 14,525 | 8,628 | 3,191 | 2,706 |
| **Together** | 28,970 | 13,722 | 7,589 | 7,659 |

For training there are 1,374 lists, for choosing a model 60 and for testing 60. The last two parts have
half of their lists in each language and always 20 records. Some training lists have fewer.

## Sources and licences

| Source | Version | Licence |
| --- | --- | --- |
| [Taiwan open-data portal](https://data.gov.tw/) | export of 2026-12-22 | [Open Government Data License 1.0](https://data.gov.tw/license), which asks for a credit. Two records in the lists are CC0 |
| [DataCite](https://datacite.org/) | sample of 2026-12-22 | CC0 1.0 for metadata |
| Data.gov, from [NTCIR-16 Data Search 2](https://huggingface.co/datasets/mpkato/ntcir_data_search) | revision `ecf8ed6` | only records marked as US Government Work, CC0 or PDDL |
| Teacher: Gemma 4 26B A4B, trained for 4 bits, as a [file of Google](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) | revision `d1c082b` | Apache 2.0 |

These are the records of the set B-v5. Its [data card](../embedding/bv5/DATA_CARD.md) says how they were
chosen, and which records with personal data were left out. The Chinese search texts for the Taiwanese
portal come from its descriptions. Credit the publisher and the portal if you use them.

## How it was made

1. **Records.** Of titles that differ only in digits, at most 5 records stay, and of each publisher at
   most 2,000. This is an in-house rule.
2. **Search texts.** The teacher read a description without title, publisher and identifiers. It wrote
   a short topic (half of the texts), a need or a question, translated it, and quoted its evidence.
   This follows [InPars](https://arxiv.org/abs/2202.05144) and
   [Promptagator](https://arxiv.org/abs/2209.11755). Of 1,995 drafts, 495 were refused:

   | Reason | Drafts |
   | --- | ---: |
   | Copies the title | 189 |
   | The teacher found on a second look that the record doesn't support it | 114 |
   | The evidence isn't in the record | 79 |
   | Asks for the same as an earlier text | 45 |
   | The teacher wrote none | 33 |
   | Other language, number of conditions, numbers or meaning of the translation | 35 |

3. **Parts.** The three parts have different publishers. No training list has a record of a publisher
   whose texts are in the other two parts. Six texts were left out because they share at least half of
   their words with a text for choosing or testing.
4. **Lists.** BM25 and the vectors of the model [r07](../embedding/bv5/MODEL_CARD.md) each ranked
   the records for both forms of the text.
   [Reciprocal rank fusion](https://doi.org/10.1145/1571941.1572114) joined the rankings. Only records
   in the language of the text stayed. This rule came after a pilot with 60 texts. In 1,346 lists, the
   record behind the text is there.
5. **Grades.** The teacher saw the search text and one record, cut after the 512 tokens that the reranker
   reads. The method is similar to [UMBRELA](https://arxiv.org/abs/2406.06519).
6. **Verdicts.** 60 pairs for each language, at most one from a list, were drawn from the training lists.
   In each, exchanging the two records would change nDCG@10. The two judges worked apart, and neither knew
   what the other or the teacher had chosen.

**Comparison with our own questions.** Every search text was compared with them, and none was too close.
A search of all texts and publishers for e-mail addresses, phone numbers and labelled contacts found
nothing.

## Known limits

- One model wrote the texts and graded the results. So its mistakes in both can agree.
- Nobody has checked the search texts one by one. They aren't what real visitors typed.
- Where the grades and the reranker disagree, two judges often saw no difference: they agreed on a
  record in 49 of 120 pairs. In 39 of these, it was the teacher's.
- Chinese means Taiwan's portal here, and English means DataCite and Data.gov.
- The model r07 isn't public. Another embedding model gives other lists.
- No model was trained with these files.

## Rebuild

The code is at the tag [`archive/51`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/51/reranker).
Its program `pool` writes the texts of all records from the files of B-v5. The grades came from a model
on a graphics card, so another machine can give slightly different ones. The files of the study had
these SHA-256:

| File | SHA-256 |
| --- | --- |
| Lists with the texts of the records | `68e75ace334d8b46dd6ca06681971d744f5c2e8c63e3e8ac4e975e4500037bfe` |
| Grades | `b8f207c5f34204f45d75e2ca50b661e11515548bcb5d8628adae6c5e2db07ecf` |
| Scores of the untrained reranker | `90f37f73c76c9aadf25691eff81195bebd4e44b3af786f3d4f9b89b221eb3644` |

Corrections go through issues in this repository. A changed file gets a new version.
