# B-v5 data card

B-v5 is the training set for the second round of the embedding study
([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)). It holds 14,313
pairs of a search query and a document that answers it, with up to four wrong documents
for each query. All sources are public. The card follows
[Datasheets for Datasets](https://arxiv.org/abs/1803.09010) (Gebru et al.).

## Motivation

The product searches a public catalog of research datasets in Chinese, English and a few
other languages. The first training set had three weaknesses for this use: most queries
were titles or keywords, 95% of the pairs had no wrong document to learn from, and some
documents had a layout that the product doesn't have. B-v5 fixes these three points.

## Composition

| Source | Pairs | Query | Document |
| --- | ---: | --- | --- |
| Taiwan open-data portal | 5,000 | Chinese, written by a model | Chinese record |
| DataCite, eight repositories | 2,574 | English, written by a model | English record |
| Data.gov | 899 | English, written by a model | English record |
| Japan e-Gov | 750 | Japanese, written by a model | Japanese record |
| Netherlands data.overheid.nl | 256 | Dutch, written by a model | Dutch record |
| NTCIR-16 Data Search 2, training topics | 556 | English and Japanese, by people, graded by people | Data.gov and e-Stat records |
| DRCD | 1,195 | Chinese, by people | Chinese Wikipedia |
| Mr. TyDi | 995 | English and Japanese, by people | Wikipedia in the same language |
| MKQA with Natural Questions | 1,310 | Chinese, Japanese and Dutch, translated by people | English Wikipedia |
| Names of Wikipedia articles | 778 | English and Japanese names | Chinese Wikipedia |

- **One row** has an ID, source, language of the query, query, document, wrong documents,
  and the IDs of all documents that are known to answer the query.
- **Documents** have the text that the product would embed. The product's own code
  makes it, at commit
  [`45b0499`](https://github.com/ThreeMonth03/depositarAI/tree/45b04995fbedf15113f2df3777e00b22f16a96f3). 1,637 pairs use a later part
  of a long record, not its beginning.
- **Families.** Titles that differ only in digits, such as years, are one family. Each
  portal gives at most one record for each family. Only the graded topics of NTCIR can
  have more. The largest family in the set has 9 pairs.
- **15% of the written queries are search words,** the others are sentences.

## Sources and licences

| Source | Version | Licence |
| --- | --- | --- |
| [Taiwan open-data portal](https://data.gov.tw/) | full export, 2026-12-22 | [Open Government Data License 1.0](https://data.gov.tw/license) |
| [Japan e-Gov](https://data.e-gov.go.jp/) | catalog API, 2026-12-22 | [Public Data License 1.0](https://www.digital.go.jp/resources/open_data/public_data_license_v1.0), see below |
| [data.overheid.nl](https://data.overheid.nl/) | records under CC0, 2026-12-22 | CC0 1.0 |
| [DataCite](https://datacite.org/) | random sample of eight repositories, 2026-12-22 | CC0 1.0 for metadata |
| [NTCIR-16 Data Search 2](https://huggingface.co/datasets/mpkato/ntcir_data_search) | revision `ecf8ed6` | Data.gov: only records marked as US Government Work, CC0 or PDDL. e-Stat: its [terms of use](https://www.e-stat.go.jp/terms-of-use), compatible with CC BY 4.0. Topics and grades: CC BY 4.0 |
| [DRCD](https://github.com/DRCKnowledgeTeam/DRCD) | commit `b944790` | CC BY-SA 3.0 |
| [Mr. TyDi](https://huggingface.co/datasets/castorini/mr-tydi) | revision `1d43c80` | Apache-2.0, Wikipedia text CC BY-SA 3.0 |
| [MKQA](https://github.com/apple/ml-mkqa) | commit `f964fe1` | CC BY-SA 3.0 |
| [Natural Questions](https://ai.google.com/research/NaturalQuestions), as [pairs](https://huggingface.co/datasets/sentence-transformers/natural-questions) | revision `f9e894e` | CC BY-SA 3.0. The page with the pairs names no licence of its own |
| [Wikipedia](https://zh.wikipedia.org/) and [Wikidata](https://www.wikidata.org/) | article revisions of 2026-12-22, title list of the dump of 2026-12-01 | CC BY-SA 4.0, and CC0 1.0 |

`bv5.toml` has the exact addresses and hashes.

**Japan e-Gov.** The terms of the site say: "本サイトで掲載・発信している情報（以下「コンテンツ」といいます。）の著作権は、特記されていない限りデジタル庁に帰属し、権利表記の記載がない限り「公共データ利用規約（第1.0版）」（PDL1.0）が適用されています。"
([terms](https://data.e-gov.go.jp/info/terms), read on 2026-12-22). In English: unless
stated otherwise, the Public Data License 1.0 applies to the information published on the
site. The sentence doesn't name catalog metadata. We read it as including them, and we
use only records whose files have an open licence too. The texts were edited: shortened,
split into parts and brought into one layout.

**Files under two licences.** Rows with text from Wikipedia are in a file of their own
under CC BY-SA. The other rows are in a second file.

## How it was made

1. **Records** are drawn at random from a seed and the record ID, with a limit for each
   publisher and one record for each family. A record needs at least 40 characters of
   description in Chinese or Japanese, 100 in Dutch and 200 in English.
2. **Queries for records** come from Gemma 4 12B, which ran on our own machine. The
   method follows [InPars](https://arxiv.org/abs/2202.05144) and
   [Promptagator](https://arxiv.org/abs/2209.11755): the model reads a record and writes
   what a person would type who needs it. The kind of query is drawn beforehand.
3. **Filters** (in-house). A query is rejected if it copies the title, talks about "this
   dataset", has the wrong language or script, or contains personal data. The same model
   then answers two questions about its query: does the record give what is asked, and is
   the language natural? Both answers need a probability of at least 0.1 for "yes". After
   a rejection, the model tries another kind of query, at most three times.
4. **Wrong documents** come from BM25 and from the unchanged base model, five each, as in
   [DPR](https://arxiv.org/abs/2004.04906). They have the language of the right document.
   A reranker removes those that may be right answers, as in
   [RocketQA](https://arxiv.org/abs/2010.08191). It removes a document if its score is less
   than 8 points below the score of the right document. This limit was set on 174 graded
   training topics of NTCIR-16. Without it, 12.5% of the candidates were highly relevant
   and 56% at least partly. With it, these were 0 of 151 and 11%. The reranker doesn't remove documents that
   people graded as wrong for a topic of NTCIR-16.
5. **Screens.** Pairs that overlap with a question set of the study were left out.
   Another agent ran this check and gave back only IDs, mixed with random ones. A document
   of a pair that was left out isn't used as a wrong document either. The exclusion list
   has 53 IDs in total. The section "Overlap screen" has the rules.

**Time on the GPU:** TODO hours of one GTX 1080 Ti. The limit was 16.

### Overlap screen

Every training row was compared with all question sets of this study. Texts are compared
by their character pieces, without spaces and punctuation (in-house rules). A row is
removed if one of these holds:

- Its query shares at least 40% of the three-character pieces with a question, or at
  least half of the six-character pieces of one stand in the other.
- Its query or its document title shares at least 50% of the three-character pieces with
  the title of a relevant dataset.
- At least half of the six-character pieces of a question stand in its document.
- Its document and the description of a relevant dataset share at least 50% of the
  three-character pieces, or at least half of the six-character pieces of one stand in
  the other.

Texts with fewer than eight six-character pieces don't count for the rules with "half".
Descriptions under 60 characters aren't compared. The thresholds were fixed before the
training data existed. The rows were removed together with random rows, so that the list
doesn't show which rows are close to a question. The same text under another ID was
removed too.

The screen compares characters, not meaning. So it can't find a question that asks the
same in other words or in another language.

### Decisions during the work

**Which model writes the queries.** Three open-weight models wrote queries for the same
60 records. Two blind judges, Claude and Codex, checked them:

| Writer | Bad (Claude) | Bad (Codex) | Bad (both) |
| --- | ---: | ---: | ---: |
| Gemma 4 12B | 8 | 14 | 7 |
| Gemma 4 E4B | 11 | 20 | 10 |
| Ministral 3 8B | 19 | 33 | 17 |

The prompt was revised once before this trial, after a first look at the output.

**No written queries in another language than the record.** The plan had about 2,000 of
them. In the trial and a pilot with 120 more records, the filters accepted 27 queries in
another language. Claude found 8 of them bad, Codex 10, both 7. Of 84 in the language of
the record, both found 2 bad. The model got names, years and terms wrong, and its own
check didn't notice. So these pairs now come from people, through MKQA and the names of
Wikipedia articles.

**What the verdicts of the judges were used for.** They set four rules: the writer, the
limit of the automatic check, the rule against copied titles, and the point above. No
verdict selected, dropped or changed a single pair. The 180 records that the
judges saw are not in the set, and neither are the 60 questions of the MKQA check below. The limit of 0.1 rests on few cases: at 0.04, both judges found 1 bad
query of 79, at 0.1 none of 64.

## Quality

| Check on a random sample | Result |
| --- | --- |
| 200 written queries, at most 11 bad | TODO |
| 200 wrong documents, at most 11 that answer the query | TODO |
| 60 Chinese MKQA questions | 12 bad for both judges |

[The protocol](../../docs/PROTOCOL.md) has the rules for the first two checks. They were
fixed before the queries were written.

**MKQA.** Claude found 13 of the 60 questions bad, Codex 16, both 12. For 9 of the 12,
the reason was the language: clumsy grammar or a wrongly translated title, but with the
right passage. For the others, the passage doesn't answer the question. Mainland wording
was rare. The judges saw only the first 500 characters of a passage, so one answer was
hidden from them. After this check, the rule for answers became stricter: the answer must
be in the part of the passage that is used, and not in the question.

## Personal data

No source file with contact fields is stored: the program that fetches a portal copies
only title, description, tags, publisher, licence and file names. All texts were then
searched for e-mail addresses, phone numbers and labelled contact persons. A record with
a match was left out:

| Source | Records left out |
| --- | ---: |
| Taiwan open-data portal | 37 |
| Japan e-Gov | 5 |
| data.overheid.nl | 149 |
| DataCite | 275 |
| Data.gov, at the draw | 228 |
| Data.gov, records graded for NTCIR | 40 |
| e-Stat, DRCD, Mr. TyDi, MKQA, article names | 0 |

The search can't find a name that stands in a text without a label. Wikipedia texts name
public persons.

## Known weaknesses

- **A model wrote about two thirds of the queries** (9,479). They show what a model thinks people ask.
  No search log was used.
- **Queries across languages** are about general knowledge and have English documents, or
  they are names of articles and not questions. No English or Japanese *question* about a
  Chinese record is in the set. The effect of the article names wasn't measured.
- **Languages.** Only Chinese, English and Japanese are measured in the study. Dutch is
  covered, because the catalog has at least five records with real Dutch text, but it
  isn't measured. Spanish, German, Indonesian, Vietnamese, Tagalog and Southern Min are
  not in the set. The catalog has fewer than five records with real text in each of them.
- **DataCite** is a random sample from the API, so the live query gives other records
  each time. The stored file is the source.
- **The base model** may have seen many of these texts. Its
  [card](https://huggingface.co/google/embeddinggemma-2) names web documents until January
  2025 and no list of sources. Wikipedia, Natural Questions and Mr. TyDi are common in the
  training of search models.
- **Same portals as the catalog.** Records with nearly the same title as a public record
  of the catalog were left out.
- **NTCIR-16.** The training topics are in the set. All test topics are left out, with
  every record that is relevant to them and every record with nearly the same title,
  because the study uses them as a public check.

## Uses

The set was made to fine-tune one embedding model for searching a dataset catalog. It
isn't a benchmark: a model wrote most queries, and nobody checked each pair.

## Rebuild and maintenance

The steps need the folder `search/` of the product at commit
`45b04995fbedf15113f2df3777e00b22f16a96f3` in front of the installed package. `bv5.toml`
has the address. The installed package of this commit lacks eight data files, among them
the tables for places and for splitting long texts. With the package alone, the steps
stop with an error.

```
export PYTHONPATH=PRODUCT:.               # PRODUCT holds the folder search/
python -m embedding.bv5.fetch ROOT        # pinned files and stored snapshots
python -m embedding.bv5.candidates ROOT
python -m embedding.bv5.write ROOT/candidates.jsonl ROOT/written.jsonl
python -m embedding.bv5.pairs ROOT
python -m embedding.bv5.rank ROOT/pairs.jsonl ROOT/pool.jsonl BASE RERANKER ROOT/ranked.jsonl
python -m embedding.bv5.build ROOT
```

The two steps on the GPU (`write` and `rank`) don't give the same bytes on other
hardware. Their results are part of the release. From them, the other steps give the same
hash on a second machine: TODO.

Corrections go through issues in this repository. A changed set gets a new version.

## References

- Gebru et al., [Datasheets for Datasets](https://arxiv.org/abs/1803.09010), 2021
- Bonifacio et al., [InPars](https://arxiv.org/abs/2202.05144), 2022
- Dai et al., [Promptagator](https://arxiv.org/abs/2209.11755), 2022
- Karpukhin et al., [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906), 2020
- Qu et al., [RocketQA](https://arxiv.org/abs/2010.08191), 2021
- Longpre et al., [MKQA](https://arxiv.org/abs/2007.15207), 2021
- Kwiatkowski et al., [Natural Questions](https://doi.org/10.1162/tacl_a_00276), 2019
- Zhang et al., [Mr. TyDi](https://arxiv.org/abs/2108.08787), 2021
- Shao et al., [DRCD](https://arxiv.org/abs/1806.00920), 2018
- Kato et al., [NTCIR-16 Data Search 2](https://research.nii.ac.jp/ntcir/workshop/OnlineProceedings16/pdf/ntcir/01-NTCIR16-OV-DATA-KatoM.pdf), 2022
- Wikimedia, [title list of the English Wikipedia](https://dumps.wikimedia.org/enwiki/20261201/), dump of 2026-12-01
