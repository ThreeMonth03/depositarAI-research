# C1 data card

## Motivation

B-v4 provides multilingual query–document pairs for adapting a text embedding
model to public catalog retrieval. Each pair identifies a positive document and
may carry explicitly mined negatives.

## Sources and licences

The pinned [Arm B ledger](arm_b.toml) records source versions, attribution and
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
served as implicit negatives. The final per-source and per-language totals
were not published. The 9,067-pair v1 ancestor had 4,753 Traditional Chinese,
1,696 English, 937 Japanese, 120 Indigenous-name and 48 Tagalog pairs. Its
other groups had 100–160 pairs each and covered Dutch, Malay, French,
Indonesian, Taiwanese, German, Vietnamese, Spanish, Korean, Thai and Russian.
Those are v1 counts before the final 37 exclusions.
[Coordinator's v1 summary](https://github.com/ThreeMonth03/depositarAI-research/issues/1#issuecomment-7620972192)

## Collection and generation process

The in-house construction method derives catalog queries from titles and
same-record tags or field terms, keeping the corresponding metadata as the
positive. Ready-made QA and retrieval sources supply their own linked
positives. Candidate negatives come from the same portal. The lexical
component uses BM25 term-frequency saturation and length normalization
with `k1 = 1.2` and `b = 0.75`. It indexes normalized character trigrams
from the title and document text, and uses the smoothed IDF
`ln((N + 1) / (df + 0.5))` for each distinct query term. The miner selects
eligible candidates from separate BM25 and base-encoder cosine rankings.
Eligibility considers differences such as place, year or publisher.
[Robertson and Zaragoza, *BM25 and Beyond*](https://doi.org/10.1561/1500000019)
· [Builder](build.py) · [Mining code](mine.py)

## Preprocessing and filtering

The build uses portal-specific field selection, language matching and
normalization. The v3 blind audit reviewed 160 positives and 60 mined
negatives. Two reviewers agreed on 218 of 220 items, and the coordinator
adjudicated the rest. V4 removed the two rejected positives, removed all
mined negatives for tag queries, and removed title negatives containing all
normalized query tokens. This reduced explicit negatives from 888 to 662.
[Filtering code](filter_mined.py) · [Audit and rebuild](../reports/phase-1-arm-b.md)

## Deduplication and contamination results

The historical screen removed 3 dev matches and 105 mirrors of the catalog's
newest 100 datasets. The coordinator removed 7 sealed overlaps at that stage.
The updated screen compared query, positive and mined-negative fields with
normalized lexical and semantic matching (0.76 trigram Jaccard and 0.90
cosine). It removed 35 additional pairs against 140 dev turns. The subsequent
sealed screen removed 0 pairs. The newest-100 mirror recheck found 0 of the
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
· [Dedup code](dedup.py) · [Public-split study](../reports/phase-2b.md)

## Digests

| Input | SHA-256 |
| --- | --- |
| Frozen B-v4 training rows | `880d2c2f20759331302eac5d980ebc85095b083856a436496325d6f54e1ee3fe` |
| Blind-checked v3 input to the final filter | `218084d5e2bfe2a4b4c4a729bfef2541fd9769843575c932fdd5abab38fac181` |

The Phase 2b [training config](phase2b.toml) pins the B-v4 input. Source
revisions and licence credits are in the [Arm B ledger](arm_b.toml).

## Intended use

Fit the text encoder for catalog retrieval and compare it against the frozen
EmbeddingGemma 2 baseline on independent evaluation splits.

## Known limits

Metadata-derived queries underrepresent how users express open-ended needs.
The audit found plausible false negatives, especially for underspecified tag
queries. Short mixed-language fields can escape language screening, and
uneven source representation limits language-by-language claims.
