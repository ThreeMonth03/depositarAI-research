# B-v5 data card

B-v5 is the training set for the second round of the embedding study
([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)). It holds 14,514
pairs of a search query and a document that answers it, with up to four wrong documents
for each query. All sources are public. The card follows
[Datasheets for Datasets](https://arxiv.org/abs/1803.09010) (Gebru et al.).

**In one minute:**

- **For** the training of a model that searches descriptions of datasets. Not for a test: most queries
  repeat words of their document, and nobody checked each pair.
- **No language model wrote a query.** 9,683 queries are titles or tags, and people wrote the other 4,831.
- **No single licence.** [Each source](#sources-and-licences) has its own. Keep the notices, and name the
  sources.
- **Public:** all pairs, in the [release `b-v5`](https://github.com/ThreeMonth03/depositarAI-research/releases/tag/b-v5).
  Only the questions that it was compared with stay private, because published questions could end up in
  training data.

## Motivation

The product searches a public catalog of research datasets in Chinese, English and a few
other languages. The first training set had four weaknesses for this use: most queries
were titles or keywords, 95% of the pairs had no wrong document to learn from, some
documents had a layout that the product doesn't have, and nobody outside could rebuild
the set. B-v5 fixes the last three. The first one stays for the portal records, because
the questions that a model wrote for them failed our check (see "Quality").

## Composition

| Source | Pairs | Query | Document |
| --- | ---: | --- | --- |
| Taiwan open-data portal | 4,990 | Chinese title (its only tag is a broad category) | the same record |
| DataCite, eight repositories | 2,670 | English title or tags | the same record |
| Data.gov | 979 | English title or tags | the same record |
| Japan e-Gov | 747 | Japanese title or tags | the same record |
| Netherlands data.overheid.nl | 297 | Dutch title or tags | the same record |
| NTCIR-16 Data Search 2, training topics | 554 | English and Japanese questions, written and graded by people | Data.gov and e-Stat records |
| DRCD | 1,195 | Chinese questions, by people | Chinese Wikipedia |
| Mr. TyDi | 995 | English and Japanese questions, by people | Wikipedia in the same language |
| MKQA with Natural Questions | 1,310 | Chinese, Japanese and Dutch questions, translated by people | English Wikipedia |
| Names of Wikipedia articles | 777 | English and Japanese names | Chinese Wikipedia |

- **One row** has an ID, source, language of the query, query, document, wrong documents,
  and in `known` the IDs of all documents that answer the query or may answer it.
- **Documents** have the text that the product would embed. The product's own code
  makes it, at commit
  [`45b0499`](https://github.com/ThreeMonth03/depositarAI/tree/45b04995fbedf15113f2df3777e00b22f16a96f3).
  2,077 pairs use a later part of a long record, not its beginning.
- **Families.** Titles that differ only in digits, such as years, are one family. Each
  portal gives at most one record for each family. Only the graded topics of NTCIR can
  have more. The largest family in the set has 9 pairs.
- **Portal records** ask with their title. A record with two or more tags asks with up to
  five tags instead in half of the cases. The build counts 8,168 pairs with a title and
  1,515 with tags. A query that stands in two records of the set is used only once.
- **Repeated queries.** A graded topic of NTCIR has up to five right documents, and each
  is a row of its own. So 122 queries stand in 510 rows. If two rows of one
  topic meet in a batch, the document of one is no wrong document for the other: each row
  lists all relevant documents of its topic in `known`, and the
  [trainer](../train.py) masks them (`known_documents`). We counted over all these rows: no
  right document is left without a mask.
- **Two files for training.** `ours.jsonl` has all pairs. `people.jsonl` has only the
  4,831 pairs whose query comes from people.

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

**Licence of each record.** We read every licence value in the four snapshots and in the
records of Data.gov. A snapshot has only records whose files are under an open licence: the
two Taiwanese and Japanese government licences in the table, CC BY 4.0 or CC0. The others
were removed: 420 records of e-Gov, two of them with a noncommercial licence and
most with none, and 27 of the Taiwan portal, under licences such as CC BY-SA that
the draw doesn't take. None of them was in the training files.

**Files under two licences.** Rows with text from Wikipedia are in a file of their own
under CC BY-SA. The other rows are in a second file.

**Wikipedia.** `wikipedia-articles.jsonl` names the article and the revision for each
Wikipedia text in the rows and in the snapshots, 5,003 in total. The link opens the text with the
list of its authors. Where the revision comes from:

| Texts | Revision |
| --- | --- |
| Article names | the one that we fetched |
| MKQA | the one that Natural Questions names |
| Mr. TyDi | that of the dump of 2019-02-01, which [TyDi](https://github.com/google-research-datasets/tydiqa#source-data) used |
| DRCD | that of the dump of 2018-03-01, the last archived one before DRCD was published. The [paper](https://arxiv.org/abs/1806.00920) names the dump of 2017-03-20 in a footnote, which we saw only after the set was made. So the text can differ a little |

In 3 of the 1,425 texts of MKQA, our title isn't the title of the article in the link. The
program that cut the title off had to guess it.

### Models that took part

No text of the set was written with one of these models. They only chose or checked:

| Model | What it did | Licence |
| --- | --- | --- |
| [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2), unchanged, revision `f9972ac` | It proposed five wrong documents for each query | Apache-2.0 |
| [Llama Nemotron Rerank 1B v2](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2/tree/828765652b05bd439c9789d2a6d093db1caa1443), revision `8287656`, the newest one at that time. The program checks the SHA-256 of `model.safetensors`, `7d60ff24db62fe6a639c4c6f4aeac3a3b32ed20939ab72a0be4b019c2219e5e0` | It removed 7,828 of the 120,537 candidates, because they may answer the query. They stand in `known` | [OpenMDW-1.1](https://openmdw.ai/license/1-1/). NVIDIA names the [Llama 3.2 Community License](https://www.llama.com/llama3_2/license/) as additional terms, because the model comes from Llama 3.2 1B |
| [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B) | It wrote the questions that failed the check. None is in the set | Apache-2.0 |
| Claude and Codex | They judged samples | No weights. The terms of [Anthropic](https://www.anthropic.com/legal/consumer-terms) and [OpenAI](https://openai.com/policies/row-terms-of-use/) forbid the training of models that compete with theirs |

**Do you train with this set?** The licence of Llama 3.2 asks nothing of the set: its rule is about the names of AI
models, and the set contains nothing of Llama. But `negatives` and `known` are results of the reranker. The
careful answer is that the name of a published model that was trained with them begins with "Llama"
([our reading](../../docs/WEIGHTS.md#why-one-name-begins-with-llama)). The other fields
don't come from it.

## How it was made

1. **Records** are drawn at random from a seed and the record ID, with a limit for each
   publisher and one record for each family. A record needs at least 40 characters of
   description in Chinese or Japanese, 100 in Dutch and 200 in English.
2. **Queries.** A portal record asks with its own title or tags. All other queries come
   from people.
3. **Filters** (in-house). A pair is dropped if the product doesn't accept its query, if it
   contains personal data, if its query or text repeats, or if a judge saw its record. It is
   also dropped if its query, title or text is nearly the same as the title of a public
   catalog record, a test topic of NTCIR-16 or the title of a record that answers one.
4. **Wrong documents** come from BM25, as in [DPR](https://arxiv.org/abs/2004.04906), and
   also from the unchanged base model, five each. They have the language of the right
   document.
   A reranker removes those that may be right answers, as in
   [RocketQA](https://arxiv.org/abs/2010.08191). It is
   [`nvidia/llama-nemotron-rerank-1b-v2`](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2/tree/828765652b05bd439c9789d2a6d093db1caa1443)
   at revision `8287656`, made from Llama 3.2 1B, under OpenMDW-1.1 and the
   [Llama 3.2 Community License](https://www.llama.com/llama3_2/license/).
   It removes a document if its score is less than 8 points below the score of the right document. This limit was set on 174 graded
   training topics of NTCIR-16. Without it, 12.5% of the candidates were highly relevant
   and 56% at least partly. With it, these were 0 of 151 and 11%.

   A document that holds the whole query word for word isn't used as a wrong document
   either (in-house). Many titles are short, such as "study trips", and a record "study
   trips of the city" answers them. This rule holds for all sources.

   For the topics of NTCIR-16, the candidates are the documents that people graded as
   wrong. The reranker scores them too, but its scores aren't used: a grade by a person
   counts more than the score of a model. A graded document is left out if it is of the same
   family as a relevant one, because it may be nearly a copy of it.
5. **Screens.** Pairs that overlap with a question set of the study were left out.
   Another agent ran this check and gave back only IDs, mixed with random ones. A document
   of a pair that was left out isn't used as a wrong document either. The exclusion list
   has 99 IDs in total, with the records that the judges saw. The section "Overlap
   screen" has the rules.

Candidates for wrong documents, and how many of them were removed because they hold the
query or because of the reranker:

| Source | Query | Pairs | With a wrong document | Candidates | Hold the query | Removed by the reranker |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Taiwan portal | zh | 4,990 | 4,988 | 39,911 | 147 | 350 |
| DataCite | en | 2,670 | 2,440 | 24,897 | 51 | 2,985 |
| DRCD | zh | 1,195 | 1,170 | 10,687 | 0 | 665 |
| Data.gov, with NTCIR | en | 1,075 | 994 | 8,677 | 114 | 1,053 |
| Japan e-Gov | ja | 747 | 712 | 5,985 | 208 | 434 |
| Article names | en | 656 | 634 | 6,299 | 0 | 1,157 |
| MKQA | ja | 577 | 548 | 3,889 | 0 | 369 |
| Mr. TyDi | ja | 498 | 497 | 4,441 | 0 | 71 |
| Mr. TyDi | en | 497 | 496 | 4,530 | 0 | 70 |
| MKQA | zh | 469 | 438 | 3,382 | 0 | 387 |
| e-Stat (NTCIR) | ja | 458 | 376 | 2,073 | 29 | 0 |
| data.overheid.nl | nl | 297 | 284 | 2,562 | 22 | 185 |
| MKQA | nl | 264 | 262 | 2,478 | 0 | 67 |
| Article names | ja | 121 | 117 | 726 | 21 | 35 |
| **Total** | | 14,514 | 13,956 | 120,537 | 592 | 7,828 |

**Time on the GPU,** with all trials and failed runs: about 15.4 hours of one GTX 1080 Ti. The limit was 26.

### Overlap screen

Every training row was compared with all question sets of this study. Texts are compared
by their character pieces, without spaces and punctuation (in-house rules). A row is
removed if one of these holds:

- Its query shares at least 40% of the three-character pieces with a question, or at
  least half of the six-character pieces of one stand in the other.
- Its query or its document title shares at least 50% of the three-character pieces with
  the title of a relevant dataset.
- At least half of the six-character pieces of a question stand in its document.
- For some of the questions: at least half of the six-character pieces of its document
  title stand in the question.
- Its document and the description of a relevant dataset share at least 50% of the
  three-character pieces, or at least half of the six-character pieces of one stand in
  the other.

Texts with fewer than eight six-character pieces don't count for the rules with "half".
Descriptions under 60 characters aren't compared. The thresholds were fixed before the
training data existed. The rows were removed together with random rows, so that the list
doesn't show which rows are close to a question. The same text under another ID was
removed too.

The author of the training data twice saw how many rows the overlap screen had found, by
source: once before the texts were fixed and once after. It saw no question, no grade and
no mark on a single row. We compared the texts before and after the first time: all pairs
from people stayed the same, and every other change follows from a written rule.

The screen compares characters, not meaning. So it can't find a question that asks the
same in other words or in another language.

### Decisions during the work

**No written queries in another language than the record.** A language model wrote queries
in a trial and a pilot with 180 records. Of 27 accepted queries in another language than
the record, Claude found 8 bad, Codex 10, both 7. Of 84 in the language of the record, both
found 2 bad. So pairs across languages come from people, through MKQA and the names of
Wikipedia articles.

**No written queries at all.** The plan was to write a question for each portal record with
Gemma 4 12B, as in [InPars](https://arxiv.org/abs/2202.05144) and
[Promptagator](https://arxiv.org/abs/2209.11755). It failed the check below.

## Quality

| Check on a random sample | Allowed | Result |
| --- | ---: | --- |
| 200 written questions | 11 bad | **31 bad, failed.** Not in the set |
| 200 wrong documents, first check | 11 that answer the query | 7, passed |
| 200 wrong documents, final file | 11 that answer the query | 6, passed |
| 60 Chinese MKQA questions | no limit | 12 bad for both judges |

[The protocol](../../docs/PROTOCOL.md) has the rules for the first two checks. They were
fixed before the first question was written.

**The wrong documents, first check.** The sample had 200 rows of the file of that time and
one wrong document of each. Rows were drawn, not queries, so one query occurred twice. Claude found 8 that answer their query, Codex 7, and 7 were the
same. Kappa is 0.93. A third judge decided the one case in which they differed. So 7 of 200
are bad (3.5%, 95% interval 2% to 7%), and the limit for the reranker score didn't change.
All values were
[published](https://github.com/ThreeMonth03/depositarAI-research/issues/26#issuecomment-8018280195)
before the judges started.

**Why there were two checks.** A review of the finished set found gaps in the written rules,
and we closed them with rules, not by hand. 330 of 14,523 rows changed (2.3%): 9 left
the set, in 304 a wrong document was removed or replaced, and in the others only the
list `known` changed. We had said before that we would check again if more than about 1% of
the rows change. So we did, although the first check had passed and 198 of its 200 items are
still the same in the final file.

**The second check** has a new sample of the final file: 200 different queries and one wrong
document of each. The program now draws queries, not rows. One of the 200 items was also in
the first sample. Claude found 8 that answer their query, Codex 7, and 5 were the same.
Kappa is 0.65. A third judge decided the 5 cases in which they differed, and 6 were bad in the
end (3%, 95% interval 1% to 6%). Again, all values were
[published](https://github.com/ThreeMonth03/depositarAI-research/issues/26#issuecomment-8021691746)
before the judges started.

The bad documents of both checks weren't removed one by one, because a check doesn't repair
single pairs.

**The written questions.** Gemma 4 12B wrote a question for 16,188 records, and 10,239 passed
the first filters. In a sample of 200, Claude found 18 bad, Codex 31, and both 17. Kappa is
0.65. A third judge decided the 15 cases in which they differed, and 31 were bad in the end
(15.5%, 95% interval 11% to 21%). Most of the bad ones asked for something that the record
doesn't say.

The protocol allows one change of the filters. We tried stronger ones: a wider rule against
questions about "this data", a reranker that keeps the best 60% of each source, and a prompt
in which the model has to name the weakest point of a question first. The reranker as a
filter is the idea of [InPars-v2](https://arxiv.org/abs/2301.01820), which keeps far fewer:
the best 10,000 of 100,000 questions. We chose them on the pilot and on one half of the
200 questions, after we had also tried two other prompts, a second model and the reranker
alone. Then we fixed them (commit `c9cd8af`) and counted the other half once:

| Half of the 200 | Accepted | Bad |
| --- | ---: | ---: |
| Used to choose the filters | 47 | 2 (4%) |
| Counted once | 37 | 4 (11%, 95% interval 4% to 25%) |

Before we wrote the filters, we had read the bad questions of both halves, so the second
half wasn't completely new to us. Even so, 11% is twice the 5.5% that the protocol allows
for the check. So we didn't run a second check, and used the fallback of the protocol:
titles and tags. In the pilot, no question of 64 had been bad for both judges. That number
was too good, because the limit of the filter had been set on the same questions.

Records that the judges saw in the trial, the pilot or the failed check are left out
everywhere: as the document of a query, also for topics that people graded, as wrong
documents, and in `known`. The same goes for a record that has the same text as one of them. This costs
three pairs. The 60 questions of the MKQA check are left out too.

**MKQA.** Claude found 13 of the 60 questions bad, Codex 16, both 12. For 9 of the 12,
the reason was the language: clumsy grammar or a wrongly translated title, but with the
right passage. For the others, the passage doesn't answer the question. Mainland wording
was rare. The judges saw only the first 500 characters of a passage, so one answer was
hidden from them. After this check, the rule for answers became stricter: the answer must
be in the part of the passage that is used, and not in the question.

## Personal data

The program that fetches a portal copies only title, description, tags, publisher, licence
and file names, and no contact fields. One function then searches every text for:

- e-mail addresses, also written out, as in "name [at] example [dot] org"
- phone numbers with a leading zero, and numbers of North America
- contacts with a label, such as "Contact:" or "corresponding author"
- names of profiles, as in "@name", links to a profile on Twitter, and the folder of a user
  on a web server, as in "~name"

Full-width digits and signs count like normal ones. A record with a match is left out of the
set and of the published snapshots. For the snapshots, the name of the publisher is searched
too:

| Source | Records left out |
| --- | ---: |
| Taiwan open-data portal | 38 |
| Japan e-Gov | 6 |
| data.overheid.nl | 149 |
| DataCite | 294 |
| **Together, in the snapshots** | **487** |
| Data.gov, at the draw | 234 |
| Data.gov, records graded for NTCIR | 46 |
| DataCite, in the text that the product makes | 1 |
| e-Stat, DRCD, Mr. TyDi, MKQA, article names | 0 |

After the last build we searched every text field of every published file again. The only
matches are record IDs, such as the numbers of tables at e-Stat. They look like phone numbers
to the search, and the text of the product contains them.

The search can't find a name that stands in a text without a label, such as an author in a
citation. Links to a repository on GitHub and ORCID numbers stay, because they name the
source of a work. Wikipedia texts name public persons.

## What the study found out about the set

The study trained with this set and with parts of it. The
[report](../../reports/embedding-second-round.md) has the results, and
[r07](MODEL_CARD.md) is the final model. These comparisons are about the data. Each has three
trainings on both sides and the 195 validation questions. The values are nDCG@10 × 100, with 95%
intervals. A lead counts as a gain if p is below 0.05 after a correction for several tests.

| Question | Compared | Lead | Result |
| --- | --- | ---: | --- |
| Is the set better than ready-made question sets? | 8,038 pairs of each: 73.65 against 68.12 | +5.53 [3.12, 8.09] | Gain |
| Do the 9,683 pairs with a title or tags help? | Only the 4,831 pairs from people, 74.59, against all pairs, 73.58 | +1.01 [−0.98, 2.89] | No clear difference |
| Do the wrong documents help? | One for each query, 73.39, against none, 73.58 | −0.19 [−1.75, 1.36] | No clear difference |

- "No clear difference" doesn't mean that there is none. The study can't tell the two sides apart.
- In the first row, both sides have only pairs with a usable wrong document, but trained without
  these documents. So the row compares two subsets, not two ways to choose wrong documents.
- In the second row, the side with fewer pairs also had fewer steps.
- The final model uses no wrong document of the set.
- Exploratory: five recipes were trained with 5,000 pairs and with all 14,514, once each. All five
  scored lower with all pairs, by 1.25 to 2.61 points. Four of them had been picked for a high
  score with 5,000 pairs, so a part of the fall was to be expected.

## Known weaknesses

- **Titles and tags are easy queries.** 67% of the queries are the title or the tags of
  their own document, and the title stands in the document too. Such pairs teach how records
  look and which words belong together. They don't show how people ask. No search log was
  used. The study found no sign that these pairs help.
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
  every record that the graders found relevant and every record with nearly the same title,
  because the study uses them as a public check.

## Uses

The set was made to fine-tune one embedding model for searching a dataset catalog, and
[r07](MODEL_CARD.md) was trained with it. It isn't a benchmark: most queries are titles or
tags, and nobody checked each pair.

## Rebuild and maintenance

`fetch` downloads every file and compares it with the hash in `bv5.toml`. No file needs an
account or a request to its owner. We opened all addresses of other owners without an
account on 2026-12-24.

| Files | Where they come from |
| --- | --- |
| catalog titles, four portal snapshots, MKQA passages, article names, ranking, exclusion list | the release of this repository |
| NTCIR-16: 2 collections, 4 files with topics, 4 with grades | the [page of the organisers](https://huggingface.co/datasets/mpkato/ntcir_data_search) on Hugging Face. They ask you to cite their papers |
| Mr. TyDi: 2 files with training questions | the [page of Castorini](https://huggingface.co/datasets/castorini/mr-tydi) on Hugging Face |
| MKQA: 1 file | the [repository of Apple](https://github.com/apple/ml-mkqa) on GitHub |
| Natural Questions: 1 file with pairs | the [page of Sentence Transformers](https://huggingface.co/datasets/sentence-transformers/natural-questions) on Hugging Face |
| DRCD: 1 file | the [repository of Delta](https://github.com/DRCKnowledgeTeam/DRCD) on GitHub |
| the folder `search/` of the product | [depositarAI](https://github.com/ThreeMonth03/depositarAI/tree/45b04995fbedf15113f2df3777e00b22f16a96f3) on GitHub. `fetch` doesn't download it |

If an owner takes a file away, `fetch` stops, and nobody can rebuild the set without a copy.
The rows and the snapshots in our release stay.

The product folder must be at commit `45b04995fbedf15113f2df3777e00b22f16a96f3`, and in front
of the installed package. The installed package of this commit lacks eight data files, among
them the tables for places and for splitting long texts. With the package alone, the steps
stop with an error.

Start the commands in the checkout. `ROOT` and `PRODUCT` are two empty folders outside of
it, and `ROOT` needs mode 700.

```sh
curl -L https://github.com/ThreeMonth03/depositarAI/archive/45b04995fbedf15113f2df3777e00b22f16a96f3.tar.gz \
  | tar -xz -C PRODUCT --strip-components 1
export PYTHONPATH=PRODUCT:.          # PRODUCT holds the folder search/
PY="uv run --group data python -B"
$PY -m embedding.bv5.fetch ROOT      # pinned files, stored snapshots and the ranking
$PY -m embedding.bv5.candidates ROOT
$PY -m embedding.bv5.pairs ROOT
$PY -m embedding.bv5.build ROOT
$PY -m embedding.bv5.attribution ROOT   # optional, reads about 2 GB more
```

These steps need no GPU. They take 8 to 17 minutes and 0.5 GB. Two machines with different
systems and Python versions gave the same file: `ours.jsonl` with the SHA-256
`c2e5a91c717be253d041a08b8bd25c2f25e895ab6839b5ff6b9f7261f25bfa43`.

The ranking comes from a step on a GPU. It takes about three hours on a GTX 1080 Ti and
doesn't give the same bytes on other hardware, so its result is part of the release. The
note in #26 has the hash of the first version of this file. A program changed it later,
without a new ranking: an entry now names its document by content and not by line. The
scores are the same. If a later rule removes a pair or a document, nothing takes its place
from outside the ranking: a pair without a ranking is left out.

```
python -m embedding.bv5.rank ROOT/pairs.jsonl ROOT/pool.jsonl BASE RERANKER OUTPUT
```

The steps `write` and `review` made and filtered the questions that failed. They aren't
needed for this set.

Report a mistake in the [Issues of this repository](https://github.com/ThreeMonth03/depositarAI-research/issues).
A changed set gets a new version.

## References

- Gebru et al., [Datasheets for Datasets](https://arxiv.org/abs/1803.09010), 2021
- Bonifacio et al., [InPars](https://arxiv.org/abs/2202.05144), 2022
- Jeronymo et al., [InPars-v2](https://arxiv.org/abs/2301.01820), 2023
- Dai et al., [Promptagator](https://arxiv.org/abs/2209.11755), 2022
- Karpukhin et al., [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906), 2020
- Qu et al., [RocketQA](https://arxiv.org/abs/2010.08191), 2021
- Longpre et al., [MKQA](https://arxiv.org/abs/2007.15207), 2021
- Kwiatkowski et al., [Natural Questions](https://doi.org/10.1162/tacl_a_00276), 2019
- Zhang et al., [Mr. TyDi](https://arxiv.org/abs/2108.08787), 2021
- Shao et al., [DRCD](https://arxiv.org/abs/1806.00920), 2018
- Kato et al., [NTCIR-16 Data Search 2](https://research.nii.ac.jp/ntcir/workshop/OnlineProceedings16/pdf/ntcir/01-NTCIR16-OV-DATA-KatoM.pdf), 2022
- Wikimedia, [title list of the English Wikipedia](https://dumps.wikimedia.org/enwiki/20261201/), dump of 2026-12-01
