# C1 data card

*Corrected on 2026-12-22 for [#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26): the final counts, who reviewed the data, the
"mirrors", the Taiwan tags and what is needed to rebuild the set.*

## Motivation

B-v4 provides multilingual query–document pairs for adapting a text embedding
model to public catalog retrieval. Each pair identifies a positive document and
may carry explicitly mined negatives.

## Sources and licences

The pinned [Arm B ledger](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/arm_b.toml) records source versions, attribution and
query/document terms. The sources retained from Arm B are:

| Source | Licence or terms in the ledger |
| --- | --- |
| Taiwan open-data portal and official Indigenous names | Taiwan OGL 1.0 for the selected metadata |
| US Data.gov | CC0 1.0 or explicitly US federal public domain |
| Japan e-Gov | PDL 1.0 for selected central government metadata |
| data.europa.eu | CC0 1.0 for portal metadata |
| Malaysia open-data portal | CC BY 4.0 |
| DRCD | CC BY-SA 3.0 for the collection and its Chinese Wikipedia text |
| Mr. TyDi v1.1 train | Apache-2.0 for the query data and CC BY-SA 3.0 for the Wikipedia snapshot |
| Wikidata and iTaigi | CC0 1.0 |

NTCIR-15 and JQaRA contributed 234 pairs to an earlier pool. Both sources were
removed after checks found mismatched or underspecified positives.
[Arm B construction and filtering report](../reports/phase-1-arm-b.md)

## Composition

The final fit used 9,030 positive pairs. Of these, 430 also carried 662
explicit hard negatives in total. Other documents in each training batch
served as implicit negatives.

| Source | Pairs | Languages |
| --- | ---: | --- |
| Taiwan open-data portal | 3,871 | Traditional Chinese |
| US Data.gov | 1,099 | English |
| Wikidata labels | 1,059 | Traditional Chinese 198, English 149, Vietnamese 149, Dutch 110, French 100, German 99, Spanish 99, Malay 57, Japanese 50, Tagalog 48 |
| Mr. TyDi | 1,046 | English 447, Japanese 150, Indonesian 149, Korean 100, Thai 100, Russian 100 |
| Japan e-Gov | 737 | Japanese |
| DRCD | 649 | Traditional Chinese |
| data.europa.eu | 199 | Dutch 50, German 50, French 50, Spanish 49 |
| iTaigi | 150 | Taiwanese |
| Official Indigenous names | 120 | Amis 34, Atayal 34, Paiwan 18, Bunun 12, Truku 8, Saisiyat 5, Puyuma 4, Sakizaya 2, others 3 |
| Malaysia open-data portal | 100 | Malay |
| **Total** | **9,030** | Traditional Chinese 4,718, English 1,695, Japanese 937, others 1,680 |

Only four portals have explicit negatives: Taiwan 170 pairs, US 165,
Japan 75 and the EU 20.

The queries are of three kinds: 3,096 titles, 2,810 lists of tags with a category
or publisher, and 3,124 others (questions from Mr. TyDi and DRCD, and names).

## Collection and generation process

The in-house construction method derives catalog queries from titles and
same-record tags or field terms, keeping the corresponding metadata as the
positive. So all 5,906 title and tag queries, 65% of the set, are copied from
their own document. The Taiwan portal has no tags. Its 1,914 "tag" queries are
made of table column names.

Ready-made QA and retrieval sources supply their own linked positives. Candidate
negatives come from the same portal. The lexical
component uses BM25 term-frequency saturation and length normalization
with `k1 = 1.2` and `b = 0.75`. It indexes normalized character trigrams
from the title and document text, and uses the smoothed IDF
`ln((N + 1) / (df + 0.5))` for each distinct query term. The miner selects
eligible candidates from separate BM25 and base-encoder cosine rankings.
Eligibility considers differences such as place, year or publisher.
[Robertson and Zaragoza, *BM25 and Beyond*](https://doi.org/10.1561/1500000019)
· [Builder](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/build.py) · [Mining code](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/mine.py)

## Preprocessing and filtering

The build uses portal-specific field selection, language matching and
normalization. The agent that built the data also did the first spot check, of
120 pairs. The v3 blind audit reviewed 160 positives and 60 mined negatives. Two
independent reviewers agreed on 218 of 220 items, and the coordinator adjudicated
the rest. The records don't say who the reviewers were.

V4 removed the two rejected positives, removed all mined negatives for tag queries, and removed title negatives containing all
normalized query tokens. This reduced explicit negatives from 888 to 662.
[Filtering code](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/filter_mined.py) · [Audit and rebuild](../reports/phase-1-arm-b.md)

## Deduplication and contamination results

The historical screen removed 3 dev matches and 105 pairs that an embedding
model placed close to one of the catalog's newest 100 datasets (cosine at least
0.88). Earlier versions of this card called them mirrors. Nobody verified that: no
ID is shared, and the highest trigram overlap of a title is 0.42. The coordinator
removed 7 sealed overlaps at that stage.
The updated screen compared query, positive and mined-negative fields with
normalized lexical and semantic matching (0.76 trigram Jaccard and 0.90
cosine). It removed 35 additional pairs against 140 dev turns. The subsequent
sealed screen removed 0 pairs. A recheck against the newest 100 found 0 of the
888 v3 negatives, and the Phase 2 dataset-ID check found zero positive or
negative overlaps with that subset.

Research #19 retrospectively screened the B-v4 query population using
the digest-verified original whole-document arm. The coordinator flagged
100 probe near-duplicate query rows out of 8,150 and reported zero held-out
drops. Applying the exclusions removed 111 positive pairs and 9 explicit
negatives from each refit arm, leaving 8,919 pairs and 653 explicit negatives
across 8,050 query rows per arm. The archived C1 checkpoint was trained on the
original 9,030 pairs before this screen.
[#19 coordinator aggregates](https://github.com/ThreeMonth03/depositarAI-research/issues/19#issuecomment-7692009809)
· [Refit input verification](https://github.com/ThreeMonth03/depositarAI-research/blob/8c24cad/embedding/chunk_screen.py#L98-L104)

The earlier public-split probe studied possible base-model overlap with
Arm R sources and was inconclusive.
[Historical deduplication aggregates](https://github.com/ThreeMonth03/depositarAI-research/issues/1#issuecomment-7622446687)
· [Dedup code](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/dedup.py) · [Public-split study](../reports/phase-2b.md)

The base model may have seen part of this set. 867 of the 1,046 Mr. TyDi queries
are also in the training set of MIRACL, and nobody knows whether EmbeddingGemma 2
was trained on it.

## Rebuilding

The code that built the candidate pool is tagged [`data-b-v4`](https://github.com/ThreeMonth03/depositarAI-research/tree/data-b-v4).
Later code gives a different pool, 9,296 candidates instead of 9,426. The last step,
from v3 to the 9,030 pairs, is `filter_mined.py` at commit
[`4709337`](https://github.com/ThreeMonth03/depositarAI-research/blob/4709337ce17a2e36488b75f44baa83106f687ff3/embedding/filter_mined.py). This was
checked on 2026-12-22: it gives the SHA-256 below again. The screens in between
weren't repeated, and the commit of the dev screen isn't in this repository. The input
files come from live portals. They aren't published, and no script here fetches
them, so nobody outside can rebuild the set today.

## Digests

| Input | SHA-256 |
| --- | --- |
| Frozen B-v4 training rows | `880d2c2f20759331302eac5d980ebc85095b083856a436496325d6f54e1ee3fe` |
| Blind-checked v3 input to the final filter | `218084d5e2bfe2a4b4c4a729bfef2541fd9769843575c932fdd5abab38fac181` |

The Phase 2b [training config](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/phase2b.toml) pins the B-v4 input. Source
revisions and licence credits are in the [Arm B ledger](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/arm_b.toml).

## Intended use

Fit the text encoder for catalog retrieval and compare it against the frozen
EmbeddingGemma 2 baseline on independent evaluation splits.

## Known limits

Metadata-derived queries underrepresent how users express open-ended needs.
The portal records aren't a random sample: the US records are the first 6,000 in
the portal's "relevance" order, and the Japanese ones are 2,900 of 18,830, mostly
the newest.
The audit found plausible false negatives, especially for underspecified tag
queries. Short mixed-language fields can escape language screening, and
uneven source representation limits language-by-language claims.
