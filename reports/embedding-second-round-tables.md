# Second round of the embedding study: all tables

This file belongs to the [report](embedding-second-round.md). It has every run, every score
and every opening of a question set. The report explains the words and says what the
numbers mean.

**How these tables were made.** The keeper of the question sets ran `embedding.report`,
`embedding.holm` and `embedding.title_words` at commit `0fe358d`, as
[the last stage, step by step](../docs/FINAL.md#8-print-the-tables-keeper) says. The metrics
by language, MRR@10 and success@10 come from the result files of the same run, and from the score
files of the search for its stages. A one-off
script, which isn't in the repository, rounded and arranged the values. It also computed the means
of the seeds, and the means for English and Japanese in section 6. The report lists what
[isn't reported](embedding-second-round.md#what-the-study-didnt-test).

**How to read them.**

- Scores are multiplied by 100 and rounded to two decimals, p-values to four. A lead is a
  difference in points. Its 95% interval stands in brackets.
- *Vectors* is the search by vectors alone. *Fused* is the same after equal-weight fusion
  with BM25. *Decided* is the search by vectors without the results on which the judges
  couldn't decide.
- *Undecided* counts such results in the top tens of all questions together. They count
  as zero in *Vectors* and *Fused*.
- No table has a column for results without a grade. The scoring program refuses to score
  while there is one, so this number is 0 for every system in every score.
- `c2` is the C2-chunk recipe of the first round, trained on the new data. `r01` to `r16`
  are the 16 random recipes.

## Contents

1. [Runs](#1-runs)
2. [Scores of the search](#2-scores-of-the-search)
3. [Scores of the final models](#3-scores-of-the-final-models)
4. [Scores by language](#4-scores-by-language)
5. [Comparisons](#5-comparisons)
6. [Questions with and without a word of the title](#6-questions-with-and-without-a-word-of-the-title)
7. [Where the gain on the test set comes from](#7-where-the-gain-on-the-test-set-comes-from)
8. [The choices of the search with the final grades](#8-the-choices-of-the-search-with-the-final-grades)
9. [Openings of the question sets](#9-openings-of-the-question-sets)
10. [Files](#10-files)

## 1. Runs

46 runs were made. **None failed, none was stopped and none was repeated:** each ended in its
first attempt. Together they held the GTX 1080 Ti for 77.15 hours, and the budget was 110.

- *Pairs* names the training file. `stage1` has 5,000 pairs, `ours` 14,514, `ours_cut` and `arm_r` 8,038
  each, and `people` 4,831.
- *Hard negatives* is the setting of the recipe for each query. *Used* is how many hard
  negatives of the file were really in the loss.
- *Epochs* is the epoch after which the fit stopped. The learning rate always falls to zero
  over three epochs, for the projection over ten.
- *Hours* include the encoding of the catalog.
- `other-negatives` is the final recipe with one hard negative for each query.
- The projections ran on a CPU, so they count zero hours of the card.

| Stage | Recipe | Seed | Pairs | Learning rate | Temperature | Hard negatives | Batch | Tokens | Epochs | Steps | Used | Hours |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | pilot | 0 | stage1 | 2e-05 | 0.05 | 1 | 64 | 384 | 1 | 79 | 4,800 | 0.61 |
| 1 | c2 | 1 | stage1 | 2e-05 | 0.05 | 0 | 64 | 384 | 3 | 237 | 0 | 1.39 |
| 1 | r01 | 1 | stage1 | 4.3e-05 | 0.05 | 2 | 64 | 384 | 3 | 237 | 9,543 | 2.24 |
| 1 | r02 | 1 | stage1 | 6.2e-05 | 0.03 | 2 | 128 | 384 | 3 | 120 | 9,543 | 2.23 |
| 1 | r03 | 1 | stage1 | 9e-05 | 0.01 | 0 | 64 | 384 | 3 | 237 | 0 | 1.38 |
| 1 | r04 | 1 | stage1 | 1.7e-05 | 0.02 | 1 | 64 | 384 | 3 | 237 | 4,800 | 1.83 |
| 1 | r05 | 1 | stage1 | 1.4e-05 | 0.03 | 2 | 64 | 384 | 3 | 237 | 9,543 | 2.23 |
| 1 | r06 | 1 | stage1 | 1.9e-05 | 0.01 | 1 | 128 | 384 | 3 | 120 | 4,800 | 1.84 |
| 1 | r07 | 1 | stage1 | 2.5e-05 | 0.02 | 0 | 64 | 384 | 3 | 237 | 0 | 1.40 |
| 1 | r08 | 1 | stage1 | 2.8e-05 | 0.02 | 1 | 128 | 384 | 3 | 120 | 4,800 | 1.83 |
| 1 | r09 | 1 | stage1 | 7.3e-06 | 0.05 | 0 | 128 | 384 | 3 | 120 | 0 | 1.39 |
| 1 | r10 | 1 | stage1 | 7.5e-05 | 0.03 | 0 | 128 | 384 | 3 | 120 | 0 | 1.39 |
| 1 | r11 | 1 | stage1 | 1.1e-05 | 0.05 | 0 | 128 | 384 | 3 | 120 | 0 | 1.39 |
| 1 | r12 | 1 | stage1 | 6.2e-06 | 0.05 | 1 | 64 | 384 | 3 | 237 | 4,800 | 1.84 |
| 1 | r13 | 1 | stage1 | 3.3e-05 | 0.03 | 0 | 64 | 384 | 3 | 237 | 0 | 1.39 |
| 1 | r14 | 1 | stage1 | 5.9e-06 | 0.01 | 1 | 128 | 384 | 3 | 120 | 4,800 | 1.83 |
| 1 | r15 | 1 | stage1 | 5.2e-05 | 0.02 | 2 | 128 | 384 | 3 | 120 | 9,543 | 2.23 |
| 1 | r16 | 1 | stage1 | 9.3e-06 | 0.01 | 2 | 64 | 384 | 3 | 237 | 9,543 | 2.23 |
| 2 | c2 | 1 | ours | 2e-05 | 0.05 | 0 | 64 | 384 | 3 | 681 | 0 | 2.52 |
| 2 | r06 | 1 | ours | 1.9e-05 | 0.01 | 1 | 128 | 384 | 3 | 342 | 13,955 | 3.82 |
| 2 | r05 | 1 | ours | 1.4e-05 | 0.03 | 2 | 64 | 384 | 3 | 681 | 27,740 | 5.00 |
| 2 | r07 | 1 | ours | 2.5e-05 | 0.02 | 0 | 64 | 384 | 3 | 681 | 0 | 2.55 |
| 2 | r08 | 1 | ours | 2.8e-05 | 0.02 | 1 | 128 | 384 | 3 | 342 | 13,955 | 3.81 |
| 3 | c2 | 2 | ours | 2e-05 | 0.05 | 0 | 64 | 384 | 1 | 227 | 0 | 0.85 |
| 3 | c2 | 3 | ours | 2e-05 | 0.05 | 0 | 64 | 384 | 1 | 227 | 0 | 0.84 |
| 3 | r07 | 2 | ours | 2.5e-05 | 0.02 | 0 | 64 | 384 | 2 | 454 | 0 | 1.45 |
| 3 | r07 | 3 | ours | 2.5e-05 | 0.02 | 0 | 64 | 384 | 2 | 454 | 0 | 1.43 |
| 5 | arm-r | 1 | arm\_r | 2.5e-05 | 0.02 | 0 | 64 | 384 | 2 | 252 | 0 | 0.96 |
| 5 | arm-r | 2 | arm\_r | 2.5e-05 | 0.02 | 0 | 64 | 384 | 2 | 252 | 0 | 0.95 |
| 5 | arm-r | 3 | arm\_r | 2.5e-05 | 0.02 | 0 | 64 | 384 | 2 | 252 | 0 | 0.95 |
| 5 | ours-cut | 1 | ours\_cut | 2.5e-05 | 0.02 | 0 | 64 | 384 | 2 | 252 | 0 | 0.93 |
| 5 | ours-cut | 2 | ours\_cut | 2.5e-05 | 0.02 | 0 | 64 | 384 | 2 | 252 | 0 | 0.91 |
| 5 | ours-cut | 3 | ours\_cut | 2.5e-05 | 0.02 | 0 | 64 | 384 | 2 | 252 | 0 | 0.91 |
| 5 | other-negatives | 1 | ours | 2.5e-05 | 0.02 | 1 | 64 | 384 | 2 | 454 | 13,955 | 2.29 |
| 5 | other-negatives | 2 | ours | 2.5e-05 | 0.02 | 1 | 64 | 384 | 2 | 454 | 13,955 | 2.31 |
| 5 | other-negatives | 3 | ours | 2.5e-05 | 0.02 | 1 | 64 | 384 | 2 | 454 | 13,955 | 2.30 |
| 5 | people-only | 1 | people | 2.5e-05 | 0.02 | 0 | 64 | 384 | 2 | 152 | 0 | 0.68 |
| 5 | people-only | 2 | people | 2.5e-05 | 0.02 | 0 | 64 | 384 | 2 | 152 | 0 | 0.69 |
| 5 | people-only | 3 | people | 2.5e-05 | 0.02 | 0 | 64 | 384 | 2 | 152 | 0 | 0.69 |
| 5 | 192-tokens | 1 | ours | 2.5e-05 | 0.02 | 0 | 64 | 192 | 2 | 454 | 0 | 1.10 |
| 5 | 192-tokens | 2 | ours | 2.5e-05 | 0.02 | 0 | 64 | 192 | 2 | 454 | 0 | 1.11 |
| 5 | 192-tokens | 3 | ours | 2.5e-05 | 0.02 | 0 | 64 | 192 | 2 | 454 | 0 | 1.09 |
| 4 | 8-bit files and vectors | – | – | – | – | – | – | – | – | – | – | 6.35 |
| 4 | projection | 1 | ours | 0.0001 | 0.02 | 0 | 64 | 384 | 10 | 2,270 | 0 | 0.00 |
| 4 | projection | 1 | ours | 0.001 | 0.02 | 0 | 64 | 384 | 10 | 2,270 | 0 | 0.00 |
| 4 | projection | 1 | ours | 0.01 | 0.02 | 0 | 64 | 384 | 10 | 2,270 | 0 | 0.00 |

| Stage | Runs | Hours | Planned hours |
| --- | ---: | ---: | ---: |
| 0 | 1 | 0.61 | – |
| 1 | 17 | 30.05 | 31 |
| 2 | 5 | 17.70 | 18 |
| 3 | 4 | 4.57 | 7 |
| 5 | 15 | 17.87 | 22 |
| 4 | 4 | 6.35 | 6.5 |

**Fits of the queue.** The training machine ran `r04` to `r16` of stage 1 by itself, one after
another, from the list `embedding/queue-stage-1.toml`. The search wrote their rows in the table
when it came to them, which is after their start. Before rounding, their hours add up to 22.81.
[#42](https://github.com/ThreeMonth03/depositarAI-research/pull/42) has the times on the clock.

## 2. Scores of the search

All scores of this section are on the validation set: 196 questions in 98 families, of which
195 count for nDCG@10 and recall. For the last one, no relevant dataset is known. For 3
questions, the dataset that they were written for didn't get grade 2.

The left part has the scores with the grades of that time. They made the choices. The right
part has the same rankings with the final grades of the validation set. The number of
undecided results is the same in both. R@20 is the share of the known relevant datasets
among the first 20 results. After each stage, a second table has MRR@10, success@10, and nDCG@10
by language. Success@10 counts all 196 questions there.

### Stage 1: 17 recipes, one seed, 5,000 pairs

| System | Vectors | Fused | Decided | R@20 vectors | R@20 fused | Undecided vectors | Undecided fused | Final: vectors | Final: fused | Final: decided | Final: R@20 vectors | Final: R@20 fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 38.80 | 38.80 | 39.49 | 50.39 | 50.39 | 52 | 52 | 38.68 | 38.68 | 39.28 | 49.69 | 49.69 |
| base | 69.32 | 56.24 | 70.37 | 81.79 | 79.10 | 104 | 83 | 68.77 | 55.71 | 69.79 | 81.08 | 78.13 |
| c2, seed 1, epoch 1 | 71.02 | 57.95 | 72.56 | 83.52 | 79.68 | 121 | 79 | 70.55 | 57.54 | 72.06 | 82.28 | 78.32 |
| c2, seed 1, epoch 2 | 73.10 | 58.08 | 74.70 | 84.82 | 80.19 | 127 | 89 | 72.53 | 57.58 | 74.08 | 83.35 | 78.96 |
| c2, seed 1, epoch 3 | 73.31 | 57.87 | 75.02 | 84.78 | 80.45 | 126 | 91 | 72.71 | 57.37 | 74.37 | 83.32 | 79.22 |
| r01, seed 1, epoch 1 | 69.72 | 55.95 | 71.35 | 84.16 | 80.12 | 113 | 83 | 69.12 | 55.42 | 70.72 | 82.37 | 78.85 |
| r01, seed 1, epoch 2 | 70.13 | 55.46 | 71.52 | 83.73 | 81.50 | 129 | 89 | 69.40 | 55.02 | 70.70 | 82.35 | 79.80 |
| r01, seed 1, epoch 3 | 70.14 | 55.36 | 71.31 | 83.24 | 81.49 | 130 | 91 | 69.38 | 54.92 | 70.50 | 81.87 | 79.89 |
| r02, seed 1, epoch 1 | 69.78 | 57.01 | 71.33 | 83.94 | 79.57 | 114 | 82 | 69.13 | 56.42 | 70.70 | 82.49 | 78.32 |
| r02, seed 1, epoch 2 | 70.22 | 56.32 | 71.75 | 84.04 | 81.63 | 120 | 86 | 69.52 | 55.85 | 70.87 | 82.64 | 80.38 |
| r02, seed 1, epoch 3 | 69.92 | 55.91 | 71.43 | 84.18 | 81.55 | 118 | 85 | 69.23 | 55.44 | 70.58 | 82.54 | 80.30 |
| r03, seed 1, epoch 1 | 61.71 | 54.08 | 62.52 | 74.83 | 76.80 | 84 | 79 | 61.34 | 53.62 | 62.13 | 73.72 | 75.82 |
| r03, seed 1, epoch 2 | 69.45 | 57.25 | 70.77 | 81.84 | 80.76 | 114 | 91 | 68.90 | 56.69 | 70.15 | 80.74 | 79.55 |
| r03, seed 1, epoch 3 | 69.62 | 57.62 | 70.91 | 82.25 | 81.66 | 112 | 89 | 69.07 | 57.06 | 70.34 | 80.90 | 80.61 |
| r04, seed 1, epoch 1 | 74.60 | 59.04 | 76.16 | 87.62 | 81.25 | 122 | 86 | 74.04 | 58.48 | 75.36 | 85.74 | 79.89 |
| r04, seed 1, epoch 2 | 73.67 | 58.98 | 75.33 | 85.51 | 81.04 | 129 | 92 | 73.01 | 58.41 | 74.58 | 83.91 | 79.45 |
| r04, seed 1, epoch 3 | 73.25 | 58.62 | 74.88 | 85.34 | 80.81 | 130 | 93 | 72.59 | 58.06 | 74.12 | 83.74 | 79.22 |
| r05, seed 1, epoch 1 | 75.50 | 58.95 | 76.97 | 87.13 | 81.40 | 127 | 88 | 74.89 | 58.41 | 76.18 | 85.34 | 80.19 |
| r05, seed 1, epoch 2 | 73.71 | 57.39 | 75.14 | 84.32 | 81.50 | 129 | 92 | 72.99 | 56.94 | 74.32 | 82.94 | 80.03 |
| r05, seed 1, epoch 3 | 73.37 | 57.59 | 74.79 | 84.75 | 81.18 | 130 | 92 | 72.67 | 57.15 | 73.96 | 83.38 | 79.72 |
| r06, seed 1, epoch 1 | 75.50 | 59.40 | 76.76 | 87.77 | 83.31 | 122 | 92 | 74.85 | 58.89 | 76.01 | 85.73 | 81.85 |
| r06, seed 1, epoch 2 | 75.50 | 59.71 | 76.90 | 86.43 | 82.99 | 117 | 93 | 74.75 | 59.13 | 76.14 | 84.40 | 81.47 |
| r06, seed 1, epoch 3 | 75.22 | 59.56 | 76.58 | 86.94 | 82.19 | 118 | 93 | 74.48 | 58.97 | 75.82 | 84.90 | 80.67 |
| r07, seed 1, epoch 1 | 71.05 | 59.13 | 72.19 | 84.78 | 80.68 | 110 | 87 | 70.55 | 58.61 | 71.61 | 83.04 | 79.46 |
| r07, seed 1, epoch 2 | 74.53 | 60.08 | 75.65 | 86.98 | 81.45 | 117 | 87 | 73.96 | 59.53 | 74.94 | 85.08 | 80.32 |
| r07, seed 1, epoch 3 | 74.69 | 59.78 | 76.01 | 87.08 | 82.39 | 119 | 86 | 74.05 | 59.22 | 75.19 | 85.30 | 80.95 |
| r08, seed 1, epoch 1 | 74.69 | 58.94 | 76.26 | 87.69 | 81.42 | 119 | 83 | 74.09 | 58.39 | 75.58 | 85.84 | 79.95 |
| r08, seed 1, epoch 2 | 74.24 | 58.51 | 75.80 | 87.61 | 81.15 | 121 | 84 | 73.54 | 57.95 | 75.01 | 85.77 | 79.35 |
| r08, seed 1, epoch 3 | 74.61 | 58.63 | 76.17 | 87.83 | 82.26 | 123 | 84 | 73.92 | 58.07 | 75.39 | 85.99 | 80.46 |
| r09, seed 1, epoch 1 | 73.31 | 58.07 | 75.10 | 85.87 | 81.79 | 126 | 97 | 72.66 | 57.56 | 74.39 | 84.38 | 80.29 |
| r09, seed 1, epoch 2 | 73.37 | 57.80 | 75.20 | 86.14 | 81.34 | 130 | 93 | 72.73 | 57.29 | 74.44 | 84.67 | 79.93 |
| r09, seed 1, epoch 3 | 73.20 | 57.73 | 75.20 | 84.93 | 81.37 | 129 | 93 | 72.56 | 57.22 | 74.44 | 83.45 | 79.95 |
| r10, seed 1, epoch 1 | 69.26 | 57.26 | 70.36 | 84.06 | 81.74 | 113 | 85 | 68.65 | 56.75 | 69.70 | 82.95 | 80.48 |
| r10, seed 1, epoch 2 | 70.84 | 57.73 | 72.49 | 86.16 | 82.35 | 123 | 98 | 70.10 | 57.17 | 71.70 | 85.18 | 81.08 |
| r10, seed 1, epoch 3 | 71.19 | 57.85 | 73.03 | 86.28 | 82.86 | 125 | 93 | 70.39 | 57.30 | 72.08 | 85.29 | 81.34 |
| r11, seed 1, epoch 1 | 74.01 | 58.44 | 75.80 | 85.71 | 81.31 | 125 | 93 | 73.36 | 57.87 | 75.08 | 84.49 | 79.81 |
| r11, seed 1, epoch 2 | 72.96 | 57.88 | 75.02 | 85.29 | 81.38 | 128 | 93 | 72.38 | 57.40 | 74.34 | 83.87 | 79.99 |
| r11, seed 1, epoch 3 | 72.81 | 57.48 | 74.82 | 84.86 | 81.08 | 129 | 93 | 72.23 | 56.99 | 74.14 | 83.45 | 79.69 |
| r12, seed 1, epoch 1 | 73.87 | 57.76 | 75.50 | 85.38 | 80.75 | 129 | 96 | 73.18 | 57.26 | 74.77 | 84.29 | 79.47 |
| r12, seed 1, epoch 2 | 73.07 | 56.90 | 74.58 | 83.58 | 80.70 | 134 | 94 | 72.33 | 56.49 | 73.71 | 82.41 | 79.20 |
| r12, seed 1, epoch 3 | 72.83 | 56.71 | 74.30 | 83.75 | 80.63 | 132 | 95 | 72.10 | 56.30 | 73.45 | 82.59 | 79.14 |
| r13, seed 1, epoch 1 | 70.83 | 58.24 | 72.20 | 86.12 | 79.72 | 114 | 86 | 70.38 | 57.81 | 71.68 | 85.03 | 78.31 |
| r13, seed 1, epoch 2 | 74.35 | 58.98 | 75.83 | 87.07 | 81.77 | 120 | 87 | 73.77 | 58.47 | 75.15 | 85.37 | 80.44 |
| r13, seed 1, epoch 3 | 74.54 | 58.49 | 75.91 | 87.37 | 82.54 | 123 | 88 | 73.95 | 58.02 | 75.21 | 85.66 | 81.21 |
| r14, seed 1, epoch 1 | 73.37 | 58.12 | 74.69 | 87.05 | 80.97 | 114 | 87 | 72.81 | 57.59 | 74.07 | 85.85 | 79.95 |
| r14, seed 1, epoch 2 | 72.92 | 58.15 | 74.27 | 86.89 | 81.12 | 115 | 87 | 72.36 | 57.61 | 73.64 | 85.60 | 80.07 |
| r14, seed 1, epoch 3 | 73.34 | 58.35 | 74.63 | 86.23 | 82.02 | 115 | 88 | 72.71 | 57.77 | 73.96 | 84.92 | 80.62 |
| r15, seed 1, epoch 1 | 71.12 | 57.71 | 73.18 | 86.23 | 81.02 | 114 | 84 | 70.36 | 57.18 | 72.29 | 84.48 | 79.52 |
| r15, seed 1, epoch 2 | 70.10 | 56.74 | 72.00 | 86.92 | 80.66 | 122 | 88 | 69.38 | 56.27 | 71.13 | 85.21 | 79.05 |
| r15, seed 1, epoch 3 | 70.31 | 56.96 | 71.98 | 86.52 | 80.91 | 123 | 91 | 69.54 | 56.48 | 71.10 | 84.90 | 79.30 |
| r16, seed 1, epoch 1 | 74.49 | 58.01 | 75.57 | 87.97 | 81.65 | 112 | 92 | 73.87 | 57.50 | 74.94 | 86.50 | 80.53 |
| r16, seed 1, epoch 2 | 74.32 | 58.36 | 75.87 | 86.94 | 81.51 | 119 | 92 | 73.54 | 57.77 | 75.05 | 85.36 | 80.08 |
| r16, seed 1, epoch 3 | 74.06 | 58.40 | 75.48 | 87.38 | 81.23 | 119 | 93 | 73.30 | 57.81 | 74.69 | 85.53 | 79.80 |

The search by vectors with the final grades, also by language:

| System | nDCG@10 | MRR@10 | Success@10 | nDCG@10, zh (n = 131) | en (n = 31) | ja (n = 20) | mixed (n = 13) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 38.68 | 39.42 | 46.94 | 42.74 | 12.96 | 50.82 | 40.44 |
| base | 68.77 | 73.57 | 79.08 | 65.29 | 67.83 | 92.24 | 69.98 |
| c2, seed 1, epoch 1 | 70.55 | 73.18 | 79.59 | 69.41 | 64.75 | 77.67 | 84.85 |
| c2, seed 1, epoch 2 | 72.53 | 75.33 | 80.61 | 70.72 | 69.15 | 84.46 | 80.44 |
| c2, seed 1, epoch 3 | 72.71 | 75.59 | 81.12 | 70.91 | 69.71 | 84.16 | 80.44 |
| r01, seed 1, epoch 1 | 69.12 | 71.68 | 79.08 | 67.80 | 67.41 | 77.71 | 73.20 |
| r01, seed 1, epoch 2 | 69.40 | 72.44 | 79.08 | 67.19 | 70.62 | 82.09 | 69.26 |
| r01, seed 1, epoch 3 | 69.38 | 72.68 | 78.57 | 67.27 | 70.41 | 81.67 | 69.31 |
| r02, seed 1, epoch 1 | 69.13 | 72.63 | 78.57 | 67.82 | 63.45 | 81.13 | 77.41 |
| r02, seed 1, epoch 2 | 69.52 | 72.47 | 80.61 | 66.70 | 69.03 | 84.75 | 75.60 |
| r02, seed 1, epoch 3 | 69.23 | 72.30 | 80.10 | 66.47 | 69.26 | 84.72 | 73.22 |
| r03, seed 1, epoch 1 | 61.34 | 63.62 | 71.94 | 59.48 | 53.13 | 77.01 | 75.46 |
| r03, seed 1, epoch 2 | 68.90 | 71.35 | 79.08 | 66.32 | 69.44 | 80.62 | 75.54 |
| r03, seed 1, epoch 3 | 69.07 | 71.22 | 80.10 | 66.57 | 66.75 | 84.80 | 75.54 |
| r04, seed 1, epoch 1 | 74.04 | 76.91 | 82.65 | 70.19 | 74.29 | 91.63 | 85.16 |
| r04, seed 1, epoch 2 | 73.01 | 75.65 | 82.14 | 70.60 | 69.87 | 88.29 | 81.31 |
| r04, seed 1, epoch 3 | 72.59 | 75.04 | 82.14 | 70.28 | 68.74 | 88.34 | 80.78 |
| r05, seed 1, epoch 1 | 74.89 | 77.85 | 82.65 | 71.97 | 73.92 | 88.84 | 85.16 |
| r05, seed 1, epoch 2 | 72.99 | 76.02 | 82.65 | 71.09 | 69.03 | 86.97 | 80.03 |
| r05, seed 1, epoch 3 | 72.67 | 75.30 | 82.65 | 70.74 | 68.54 | 87.04 | 79.89 |
| r06, seed 1, epoch 1 | 74.85 | 78.36 | 83.67 | 71.58 | 74.20 | 90.11 | 85.80 |
| r06, seed 1, epoch 2 | 74.75 | 77.56 | 83.16 | 71.91 | 71.52 | 90.24 | 87.25 |
| r06, seed 1, epoch 3 | 74.48 | 77.25 | 83.16 | 71.77 | 71.56 | 90.30 | 84.38 |
| r07, seed 1, epoch 1 | 70.55 | 72.51 | 80.10 | 67.93 | 66.57 | 84.55 | 84.97 |
| r07, seed 1, epoch 2 | 73.96 | 77.15 | 81.63 | 69.95 | 73.85 | 91.89 | 87.08 |
| r07, seed 1, epoch 3 | 74.05 | 77.14 | 82.65 | 70.01 | 74.61 | 89.97 | 88.92 |
| r08, seed 1, epoch 1 | 74.09 | 77.20 | 83.16 | 71.07 | 72.21 | 89.56 | 85.16 |
| r08, seed 1, epoch 2 | 73.54 | 76.61 | 83.67 | 69.62 | 74.29 | 90.48 | 85.16 |
| r08, seed 1, epoch 3 | 73.92 | 77.19 | 83.67 | 70.14 | 74.46 | 90.53 | 85.16 |
| r09, seed 1, epoch 1 | 72.66 | 76.42 | 81.63 | 69.44 | 73.33 | 86.35 | 82.47 |
| r09, seed 1, epoch 2 | 72.73 | 76.31 | 81.63 | 70.48 | 70.81 | 84.10 | 82.47 |
| r09, seed 1, epoch 3 | 72.56 | 76.17 | 80.61 | 70.49 | 69.93 | 83.75 | 82.47 |
| r10, seed 1, epoch 1 | 68.65 | 70.57 | 80.61 | 66.64 | 64.64 | 80.46 | 80.30 |
| r10, seed 1, epoch 2 | 70.10 | 71.85 | 81.12 | 67.14 | 69.10 | 83.94 | 81.02 |
| r10, seed 1, epoch 3 | 70.39 | 71.87 | 81.63 | 67.24 | 70.57 | 84.23 | 80.45 |
| r11, seed 1, epoch 1 | 73.36 | 77.50 | 82.14 | 70.59 | 73.59 | 85.60 | 81.86 |
| r11, seed 1, epoch 2 | 72.38 | 75.40 | 80.61 | 70.79 | 69.62 | 80.52 | 82.47 |
| r11, seed 1, epoch 3 | 72.23 | 75.44 | 80.61 | 70.60 | 69.61 | 80.56 | 82.12 |
| r12, seed 1, epoch 1 | 73.18 | 77.27 | 81.12 | 70.27 | 71.14 | 88.77 | 83.42 |
| r12, seed 1, epoch 2 | 72.33 | 77.06 | 80.10 | 69.53 | 69.50 | 86.75 | 85.16 |
| r12, seed 1, epoch 3 | 72.10 | 76.62 | 80.10 | 69.53 | 69.60 | 85.87 | 82.80 |
| r13, seed 1, epoch 1 | 70.38 | 72.59 | 81.12 | 69.19 | 62.36 | 81.19 | 84.85 |
| r13, seed 1, epoch 2 | 73.77 | 76.12 | 83.16 | 70.48 | 75.25 | 85.95 | 84.64 |
| r13, seed 1, epoch 3 | 73.95 | 76.43 | 83.16 | 70.74 | 73.49 | 88.74 | 84.64 |
| r14, seed 1, epoch 1 | 72.81 | 76.31 | 82.65 | 69.42 | 72.28 | 91.54 | 79.48 |
| r14, seed 1, epoch 2 | 72.36 | 75.33 | 82.14 | 69.30 | 70.79 | 90.18 | 79.48 |
| r14, seed 1, epoch 3 | 72.71 | 75.76 | 82.65 | 69.63 | 71.75 | 90.18 | 79.18 |
| r15, seed 1, epoch 1 | 70.36 | 73.05 | 81.63 | 69.60 | 62.22 | 82.44 | 78.90 |
| r15, seed 1, epoch 2 | 69.38 | 71.57 | 81.12 | 68.49 | 60.14 | 85.14 | 76.21 |
| r15, seed 1, epoch 3 | 69.54 | 71.77 | 81.63 | 68.48 | 60.25 | 86.19 | 76.83 |
| r16, seed 1, epoch 1 | 73.87 | 77.01 | 83.16 | 70.88 | 72.58 | 90.07 | 82.22 |
| r16, seed 1, epoch 2 | 73.54 | 76.83 | 83.16 | 71.20 | 69.66 | 87.20 | 85.41 |
| r16, seed 1, epoch 3 | 73.30 | 76.29 | 83.16 | 70.96 | 69.41 | 87.16 | 84.84 |

### Stage 2: the best 4 and the C2-chunk recipe, all pairs

| System | Vectors | Fused | Decided | R@20 vectors | R@20 fused | Undecided vectors | Undecided fused | Final: vectors | Final: fused | Final: decided | Final: R@20 vectors | Final: R@20 fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 38.80 | 38.80 | 39.49 | 50.36 | 50.36 | 52 | 52 | 38.68 | 38.68 | 39.28 | 49.69 | 49.69 |
| base | 69.31 | 56.23 | 70.38 | 82.13 | 79.08 | 104 | 83 | 68.77 | 55.71 | 69.79 | 81.08 | 78.13 |
| c2, seed 1, epoch 1 | 71.55 | 57.29 | 73.35 | 86.44 | 81.29 | 124 | 88 | 70.99 | 56.83 | 72.71 | 84.97 | 79.97 |
| c2, seed 1, epoch 2 | 71.37 | 56.51 | 73.11 | 84.78 | 81.10 | 129 | 95 | 70.64 | 56.00 | 72.28 | 83.49 | 79.71 |
| c2, seed 1, epoch 3 | 71.40 | 56.56 | 73.32 | 84.90 | 80.62 | 131 | 98 | 70.67 | 56.04 | 72.47 | 83.55 | 79.30 |
| r06, seed 1, epoch 1 | 72.66 | 58.11 | 74.42 | 85.97 | 81.85 | 120 | 90 | 72.06 | 57.55 | 73.62 | 84.51 | 80.57 |
| r06, seed 1, epoch 2 | 73.13 | 58.54 | 75.03 | 86.02 | 82.12 | 124 | 96 | 72.49 | 57.99 | 74.20 | 84.47 | 80.93 |
| r06, seed 1, epoch 3 | 73.07 | 58.58 | 75.06 | 85.67 | 81.80 | 127 | 94 | 72.42 | 58.06 | 74.23 | 84.18 | 80.53 |
| r05, seed 1, epoch 1 | 72.98 | 58.28 | 74.53 | 84.73 | 82.27 | 128 | 96 | 72.28 | 57.72 | 73.81 | 83.29 | 80.93 |
| r05, seed 1, epoch 2 | 72.16 | 57.37 | 73.89 | 84.38 | 81.16 | 129 | 95 | 71.33 | 56.79 | 72.91 | 82.85 | 79.90 |
| r05, seed 1, epoch 3 | 71.63 | 57.21 | 73.35 | 84.19 | 81.18 | 132 | 94 | 70.80 | 56.63 | 72.39 | 82.67 | 79.93 |
| r07, seed 1, epoch 1 | 71.77 | 57.67 | 73.62 | 86.12 | 80.52 | 122 | 94 | 70.93 | 57.02 | 72.70 | 84.76 | 79.01 |
| r07, seed 1, epoch 2 | 73.59 | 57.68 | 75.44 | 85.44 | 81.93 | 122 | 95 | 72.80 | 57.09 | 74.47 | 84.11 | 80.54 |
| r07, seed 1, epoch 3 | 73.50 | 58.07 | 75.14 | 86.20 | 81.52 | 126 | 97 | 72.64 | 57.43 | 74.16 | 84.83 | 80.02 |
| r08, seed 1, epoch 1 | 73.05 | 57.71 | 75.06 | 87.85 | 82.07 | 120 | 92 | 72.43 | 57.14 | 74.32 | 86.25 | 80.73 |
| r08, seed 1, epoch 2 | 72.41 | 57.72 | 74.28 | 86.27 | 81.28 | 127 | 93 | 71.77 | 57.18 | 73.55 | 84.74 | 79.94 |
| r08, seed 1, epoch 3 | 72.49 | 57.34 | 74.40 | 86.44 | 81.52 | 127 | 92 | 71.85 | 56.81 | 73.68 | 84.83 | 80.11 |

The search by vectors with the final grades, also by language:

| System | nDCG@10 | MRR@10 | Success@10 | nDCG@10, zh (n = 131) | en (n = 31) | ja (n = 20) | mixed (n = 13) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 38.68 | 39.42 | 46.94 | 42.74 | 12.96 | 50.82 | 40.44 |
| base | 68.77 | 73.57 | 79.08 | 65.29 | 67.83 | 92.24 | 69.98 |
| c2, seed 1, epoch 1 | 70.99 | 73.94 | 81.63 | 70.52 | 63.92 | 78.83 | 80.44 |
| c2, seed 1, epoch 2 | 70.64 | 73.47 | 81.12 | 69.41 | 65.34 | 79.56 | 81.86 |
| c2, seed 1, epoch 3 | 70.67 | 73.56 | 81.12 | 68.89 | 67.38 | 80.21 | 81.80 |
| r06, seed 1, epoch 1 | 72.06 | 74.66 | 82.14 | 69.52 | 67.03 | 87.52 | 85.83 |
| r06, seed 1, epoch 2 | 72.49 | 74.96 | 81.63 | 70.10 | 68.21 | 87.68 | 83.34 |
| r06, seed 1, epoch 3 | 72.42 | 74.94 | 81.63 | 69.96 | 67.95 | 87.60 | 84.49 |
| r05, seed 1, epoch 1 | 72.28 | 74.39 | 81.12 | 70.75 | 70.05 | 82.80 | 76.79 |
| r05, seed 1, epoch 2 | 71.33 | 73.79 | 81.63 | 69.76 | 66.69 | 86.31 | 75.24 |
| r05, seed 1, epoch 3 | 70.80 | 72.91 | 81.63 | 69.35 | 67.08 | 83.22 | 75.24 |
| r07, seed 1, epoch 1 | 70.93 | 73.94 | 81.12 | 69.41 | 62.46 | 85.53 | 83.96 |
| r07, seed 1, epoch 2 | 72.80 | 76.17 | 82.14 | 70.20 | 67.60 | 91.04 | 83.25 |
| r07, seed 1, epoch 3 | 72.64 | 75.97 | 82.14 | 70.21 | 66.27 | 92.05 | 82.43 |
| r08, seed 1, epoch 1 | 72.43 | 75.21 | 82.14 | 70.92 | 67.44 | 85.78 | 79.02 |
| r08, seed 1, epoch 2 | 71.77 | 74.40 | 81.63 | 69.22 | 68.17 | 86.05 | 84.09 |
| r08, seed 1, epoch 3 | 71.85 | 73.99 | 82.14 | 69.62 | 66.94 | 86.15 | 84.09 |

### Stage 3: r07 and the C2-chunk recipe, three seeds

| System | Vectors | Fused | Decided | R@20 vectors | R@20 fused | Undecided vectors | Undecided fused | Final: vectors | Final: fused | Final: decided | Final: R@20 vectors | Final: R@20 fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 38.80 | 38.80 | 39.49 | 50.36 | 50.36 | 52 | 52 | 38.68 | 38.68 | 39.28 | 49.69 | 49.69 |
| base | 69.31 | 56.23 | 70.38 | 82.12 | 79.08 | 104 | 83 | 68.77 | 55.71 | 69.79 | 81.08 | 78.13 |
| c2, seed 1, epoch 1 | 71.55 | 57.29 | 73.35 | 86.43 | 81.29 | 124 | 88 | 70.99 | 56.83 | 72.71 | 84.97 | 79.97 |
| c2, seed 2, epoch 1 | 70.63 | 56.98 | 72.65 | 83.74 | 79.89 | 127 | 90 | 70.04 | 56.54 | 71.91 | 82.51 | 78.70 |
| c2, seed 3, epoch 1 | 67.21 | 56.60 | 69.29 | 82.16 | 78.10 | 118 | 87 | 66.70 | 56.16 | 68.68 | 81.05 | 77.06 |
| r07, seed 1, epoch 2 | 73.59 | 57.68 | 75.44 | 85.45 | 81.93 | 122 | 95 | 72.80 | 57.09 | 74.47 | 84.11 | 80.54 |
| r07, seed 2, epoch 2 | 74.66 | 58.87 | 76.49 | 86.69 | 82.74 | 126 | 93 | 73.91 | 58.27 | 75.57 | 85.26 | 81.35 |
| r07, seed 3, epoch 2 | 73.00 | 58.58 | 74.24 | 85.32 | 79.82 | 118 | 87 | 72.38 | 58.09 | 73.55 | 83.72 | 78.57 |

The search by vectors with the final grades, also by language:

| System | nDCG@10 | MRR@10 | Success@10 | nDCG@10, zh (n = 131) | en (n = 31) | ja (n = 20) | mixed (n = 13) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 38.68 | 39.42 | 46.94 | 42.74 | 12.96 | 50.82 | 40.44 |
| base | 68.77 | 73.57 | 79.08 | 65.29 | 67.83 | 92.24 | 69.98 |
| c2, seed 1, epoch 1 | 70.99 | 73.94 | 81.63 | 70.52 | 63.92 | 78.83 | 80.44 |
| c2, seed 2, epoch 1 | 70.04 | 72.62 | 80.61 | 68.96 | 66.16 | 76.33 | 80.44 |
| c2, seed 3, epoch 1 | 66.70 | 68.69 | 79.08 | 65.47 | 59.88 | 76.46 | 80.44 |
| r07, seed 1, epoch 2 | 72.80 | 76.17 | 82.14 | 70.20 | 67.60 | 91.04 | 83.25 |
| r07, seed 2, epoch 2 | 73.91 | 77.29 | 82.65 | 71.33 | 72.33 | 86.31 | 84.54 |
| r07, seed 3, epoch 2 | 72.38 | 75.84 | 80.61 | 69.87 | 69.69 | 85.95 | 83.26 |

### Stage 5: the ablations, three seeds each

These were scored once, with the grades of that time. They are a little lower than those of
stage 3 for the same models, because more relevant datasets were known by then. All 196 questions count for
success@10.

| System | Vectors | Fused | Decided | MRR@10 vectors | MRR@10 fused | Success@10 vectors | Success@10 fused | R@20 vectors | R@20 fused | Undecided vectors | Undecided fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 38.69 | 38.69 | 39.38 | 39.42 | 39.42 | 46.94 | 46.94 | 50.11 | 50.11 | 52 | 52 |
| base | 69.17 | 56.10 | 70.24 | 73.57 | 57.88 | 79.08 | 70.41 | 81.79 | 78.74 | 104 | 83 |
| r07, seed 1, epoch 2 | 73.39 | 57.56 | 75.18 | 76.17 | 58.97 | 82.14 | 71.43 | 85.11 | 81.47 | 122 | 95 |
| r07, seed 2, epoch 2 | 74.49 | 58.73 | 76.28 | 77.29 | 59.30 | 82.65 | 75.00 | 86.28 | 82.29 | 126 | 93 |
| r07, seed 3, epoch 2 | 72.85 | 58.45 | 74.08 | 75.84 | 60.33 | 80.61 | 72.45 | 84.81 | 79.47 | 118 | 87 |
| arm-r, seed 1, epoch 2 | 65.98 | 56.82 | 67.32 | 67.54 | 58.68 | 79.08 | 70.41 | 80.17 | 77.18 | 97 | 79 |
| arm-r, seed 2, epoch 2 | 70.27 | 57.29 | 72.00 | 73.15 | 59.07 | 81.12 | 70.92 | 83.08 | 79.63 | 103 | 81 |
| arm-r, seed 3, epoch 2 | 68.10 | 57.24 | 69.65 | 70.29 | 59.36 | 81.12 | 71.43 | 83.17 | 78.89 | 100 | 83 |
| ours-cut, seed 1, epoch 2 | 71.35 | 56.79 | 72.80 | 73.20 | 58.28 | 81.63 | 72.96 | 85.98 | 80.07 | 114 | 89 |
| ours-cut, seed 2, epoch 2 | 74.41 | 59.03 | 75.78 | 76.87 | 60.39 | 82.14 | 73.98 | 84.35 | 80.38 | 116 | 93 |
| ours-cut, seed 3, epoch 2 | 75.20 | 58.84 | 76.11 | 77.53 | 60.05 | 82.65 | 73.98 | 84.86 | 79.82 | 118 | 85 |
| other-negatives, seed 1, epoch 2 | 71.76 | 56.86 | 73.96 | 74.17 | 57.36 | 80.10 | 70.41 | 83.98 | 79.56 | 123 | 97 |
| other-negatives, seed 2, epoch 2 | 74.29 | 58.49 | 76.21 | 77.66 | 59.83 | 81.63 | 72.96 | 86.34 | 81.73 | 145 | 101 |
| other-negatives, seed 3, epoch 2 | 74.11 | 59.19 | 76.19 | 75.91 | 60.08 | 84.18 | 74.49 | 88.18 | 83.24 | 125 | 97 |
| people-only, seed 1, epoch 2 | 74.83 | 58.13 | 75.87 | 77.60 | 59.02 | 84.69 | 72.96 | 87.09 | 83.52 | 124 | 91 |
| people-only, seed 2, epoch 2 | 73.77 | 58.81 | 74.75 | 76.26 | 59.57 | 84.18 | 75.00 | 87.15 | 82.52 | 125 | 92 |
| people-only, seed 3, epoch 2 | 75.18 | 58.69 | 76.47 | 78.07 | 59.27 | 83.67 | 74.49 | 86.14 | 81.79 | 118 | 90 |
| 192-tokens, seed 1, epoch 2 | 70.77 | 57.42 | 72.86 | 73.05 | 59.14 | 81.12 | 72.45 | 83.19 | 81.26 | 115 | 91 |
| 192-tokens, seed 2, epoch 2 | 71.27 | 57.24 | 72.83 | 73.62 | 58.23 | 80.61 | 73.47 | 83.30 | 79.80 | 124 | 90 |
| 192-tokens, seed 3, epoch 2 | 72.05 | 59.15 | 73.39 | 75.27 | 60.81 | 80.61 | 74.49 | 85.40 | 79.91 | 118 | 88 |

### Stage 4: the projection

One matrix on the frozen vectors of the base. The validation set chose the learning rate and the
epoch: 0.0001 and epoch 8. The grades are the final ones.

| System | Vectors | Fused | Decided | R@20 vectors | R@20 fused | Undecided vectors | Undecided fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 38.68 | 38.68 | 39.28 | 49.69 | 49.69 | 52 | 52 |
| base | 68.77 | 55.71 | 69.79 | 81.08 | 78.13 | 104 | 83 |
| projection-86f151016547-0.0001, seed 1, epoch 1 | 69.07 | 56.45 | 70.42 | 81.83 | 79.99 | 103 | 85 |
| projection-86f151016547-0.0001, seed 1, epoch 2 | 68.93 | 56.43 | 70.01 | 79.77 | 79.40 | 104 | 84 |
| projection-86f151016547-0.0001, seed 1, epoch 3 | 67.88 | 56.70 | 69.08 | 79.52 | 79.37 | 105 | 85 |
| projection-86f151016547-0.0001, seed 1, epoch 4 | 68.19 | 56.28 | 69.41 | 80.32 | 78.99 | 105 | 81 |
| projection-86f151016547-0.0001, seed 1, epoch 5 | 68.59 | 56.76 | 69.81 | 82.07 | 79.46 | 107 | 87 |
| projection-86f151016547-0.0001, seed 1, epoch 6 | 68.74 | 56.49 | 69.89 | 81.74 | 79.63 | 106 | 86 |
| projection-86f151016547-0.0001, seed 1, epoch 7 | 69.34 | 56.60 | 70.35 | 81.91 | 79.60 | 106 | 86 |
| projection-86f151016547-0.0001, seed 1, epoch 8 | 69.77 | 56.94 | 70.95 | 81.71 | 79.60 | 108 | 85 |
| projection-86f151016547-0.0001, seed 1, epoch 9 | 69.47 | 56.55 | 70.76 | 81.24 | 79.60 | 108 | 86 |
| rate 0.0001, epoch 10 | 69.54 | 56.82 | 70.67 | 81.07 | 79.60 | 106 | 85 |
| projection-86f151016547-0.001, seed 1, epoch 1 | 61.44 | 54.46 | 62.24 | 78.18 | 76.35 | 84 | 75 |
| projection-86f151016547-0.001, seed 1, epoch 2 | 61.29 | 53.77 | 62.28 | 77.68 | 74.58 | 91 | 72 |
| projection-86f151016547-0.001, seed 1, epoch 3 | 60.08 | 54.74 | 60.94 | 74.22 | 73.92 | 93 | 78 |
| projection-86f151016547-0.001, seed 1, epoch 4 | 59.71 | 53.26 | 61.04 | 74.35 | 74.21 | 94 | 81 |
| projection-86f151016547-0.001, seed 1, epoch 5 | 60.66 | 53.82 | 61.85 | 77.16 | 73.55 | 102 | 87 |
| projection-86f151016547-0.001, seed 1, epoch 6 | 60.53 | 54.95 | 62.09 | 76.66 | 75.10 | 100 | 80 |
| projection-86f151016547-0.001, seed 1, epoch 7 | 60.59 | 53.87 | 62.04 | 77.39 | 74.04 | 96 | 82 |
| projection-86f151016547-0.001, seed 1, epoch 8 | 60.18 | 54.54 | 61.33 | 77.16 | 74.44 | 102 | 85 |
| projection-86f151016547-0.001, seed 1, epoch 9 | 60.75 | 54.79 | 62.40 | 77.67 | 73.97 | 97 | 88 |
| rate 0.001, epoch 10 | 61.72 | 55.56 | 63.25 | 77.14 | 74.44 | 99 | 88 |
| projection-86f151016547-0.01, seed 1, epoch 1 | 41.98 | 48.32 | 42.68 | 60.73 | 68.52 | 71 | 72 |
| projection-86f151016547-0.01, seed 1, epoch 2 | 47.01 | 46.99 | 47.52 | 64.32 | 65.99 | 68 | 78 |
| projection-86f151016547-0.01, seed 1, epoch 3 | 43.85 | 47.00 | 44.30 | 61.31 | 66.60 | 85 | 77 |
| projection-86f151016547-0.01, seed 1, epoch 4 | 44.77 | 48.63 | 45.17 | 61.03 | 64.99 | 78 | 76 |
| projection-86f151016547-0.01, seed 1, epoch 5 | 46.16 | 48.19 | 47.16 | 64.41 | 67.32 | 82 | 81 |
| projection-86f151016547-0.01, seed 1, epoch 6 | 46.21 | 48.63 | 46.72 | 62.46 | 66.08 | 89 | 78 |
| projection-86f151016547-0.01, seed 1, epoch 7 | 45.82 | 47.75 | 46.50 | 61.52 | 64.68 | 75 | 81 |
| projection-86f151016547-0.01, seed 1, epoch 8 | 46.42 | 49.15 | 46.94 | 61.67 | 65.27 | 79 | 76 |
| projection-86f151016547-0.01, seed 1, epoch 9 | 48.79 | 49.41 | 49.21 | 63.75 | 66.61 | 83 | 82 |
| rate 0.01, epoch 10 | 49.47 | 49.81 | 49.90 | 63.78 | 67.36 | 82 | 79 |

The search by vectors, also by language:

| System | nDCG@10 | MRR@10 | Success@10 | nDCG@10, zh (n = 131) | en (n = 31) | ja (n = 20) | mixed (n = 13) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 38.68 | 39.42 | 46.94 | 42.74 | 12.96 | 50.82 | 40.44 |
| base | 68.77 | 73.57 | 79.08 | 65.29 | 67.83 | 92.24 | 69.98 |
| projection-86f151016547-0.0001, seed 1, epoch 1 | 69.07 | 73.55 | 79.59 | 65.28 | 69.41 | 90.49 | 73.44 |
| projection-86f151016547-0.0001, seed 1, epoch 2 | 68.93 | 73.50 | 78.57 | 65.18 | 69.47 | 89.82 | 73.30 |
| projection-86f151016547-0.0001, seed 1, epoch 3 | 67.88 | 71.98 | 78.57 | 64.17 | 67.50 | 88.07 | 75.04 |
| projection-86f151016547-0.0001, seed 1, epoch 4 | 68.19 | 72.39 | 78.57 | 64.65 | 67.82 | 88.07 | 74.12 |
| projection-86f151016547-0.0001, seed 1, epoch 5 | 68.59 | 73.12 | 78.57 | 64.54 | 70.44 | 88.45 | 74.36 |
| projection-86f151016547-0.0001, seed 1, epoch 6 | 68.74 | 73.36 | 78.57 | 64.54 | 70.45 | 88.85 | 76.04 |
| projection-86f151016547-0.0001, seed 1, epoch 7 | 69.34 | 74.07 | 79.08 | 65.41 | 70.45 | 88.85 | 76.17 |
| projection-86f151016547-0.0001, seed 1, epoch 8 | 69.77 | 74.89 | 78.57 | 65.47 | 71.70 | 90.70 | 76.22 |
| projection-86f151016547-0.0001, seed 1, epoch 9 | 69.47 | 74.23 | 78.57 | 65.16 | 71.09 | 90.70 | 76.28 |
| rate 0.0001, epoch 10 | 69.54 | 74.25 | 78.57 | 65.34 | 71.09 | 90.30 | 76.22 |
| projection-86f151016547-0.001, seed 1, epoch 1 | 61.44 | 64.54 | 75.51 | 57.44 | 65.67 | 78.78 | 64.92 |
| projection-86f151016547-0.001, seed 1, epoch 2 | 61.29 | 63.31 | 75.51 | 57.62 | 61.88 | 80.19 | 67.74 |
| projection-86f151016547-0.001, seed 1, epoch 3 | 60.08 | 62.22 | 71.94 | 57.22 | 61.58 | 74.30 | 63.41 |
| projection-86f151016547-0.001, seed 1, epoch 4 | 59.71 | 61.54 | 71.94 | 56.82 | 59.85 | 75.04 | 65.00 |
| projection-86f151016547-0.001, seed 1, epoch 5 | 60.66 | 62.68 | 72.96 | 57.82 | 59.98 | 77.97 | 64.18 |
| projection-86f151016547-0.001, seed 1, epoch 6 | 60.53 | 62.41 | 74.49 | 56.63 | 62.88 | 78.41 | 66.74 |
| projection-86f151016547-0.001, seed 1, epoch 7 | 60.59 | 62.63 | 75.00 | 58.22 | 58.48 | 75.40 | 66.74 |
| projection-86f151016547-0.001, seed 1, epoch 8 | 60.18 | 61.95 | 76.02 | 57.19 | 59.51 | 80.99 | 59.86 |
| projection-86f151016547-0.001, seed 1, epoch 9 | 60.75 | 62.44 | 75.51 | 57.38 | 61.16 | 83.13 | 59.38 |
| rate 0.001, epoch 10 | 61.72 | 63.07 | 77.04 | 58.71 | 61.69 | 83.00 | 59.38 |
| projection-86f151016547-0.01, seed 1, epoch 1 | 41.98 | 43.54 | 57.65 | 40.98 | 35.65 | 52.65 | 50.72 |
| projection-86f151016547-0.01, seed 1, epoch 2 | 47.01 | 48.97 | 62.76 | 44.63 | 46.05 | 62.59 | 49.36 |
| projection-86f151016547-0.01, seed 1, epoch 3 | 43.85 | 45.63 | 58.67 | 43.07 | 37.49 | 58.63 | 44.10 |
| projection-86f151016547-0.01, seed 1, epoch 4 | 44.77 | 47.60 | 54.59 | 43.20 | 38.22 | 62.11 | 49.57 |
| projection-86f151016547-0.01, seed 1, epoch 5 | 46.16 | 47.82 | 61.22 | 44.80 | 39.14 | 63.01 | 50.69 |
| projection-86f151016547-0.01, seed 1, epoch 6 | 46.21 | 48.62 | 60.20 | 44.93 | 38.54 | 66.71 | 45.82 |
| projection-86f151016547-0.01, seed 1, epoch 7 | 45.82 | 47.85 | 59.18 | 45.19 | 34.67 | 65.17 | 49.03 |
| projection-86f151016547-0.01, seed 1, epoch 8 | 46.42 | 49.46 | 58.67 | 45.48 | 35.14 | 67.56 | 50.30 |
| projection-86f151016547-0.01, seed 1, epoch 9 | 48.79 | 52.28 | 61.22 | 46.98 | 41.17 | 69.36 | 53.52 |
| rate 0.01, epoch 10 | 49.47 | 52.66 | 62.76 | 47.64 | 42.31 | 69.29 | 54.52 |

## 3. Scores of the final models

MRR@10 is the mean of one divided by the rank of the first relevant result. Success@10 is the
share of questions whose own dataset is among the first ten and has grade 2. R@20 and R@50 are
the shares of the known relevant datasets among the first 20 and 50 results. The number of
questions behind a mean is *n*.

### Test set, 8-bit format

300 questions in 150 families. For 2 questions, the dataset that they were written for didn't get
grade 2. n = 299, and 300 for success@10.

| System | nDCG@10 vectors | fused | decided | MRR@10 vectors | fused | Success@10 vectors | fused | R@20 vectors | fused | R@50 vectors | fused | Undecided vectors | fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 34.09 | 34.09 | 34.89 | 35.24 | 35.24 | 43.67 | 43.67 | 48.27 | 48.27 | 54.70 | 54.70 | 92 | 92 |
| base | 67.82 | 53.97 | 69.24 | 69.60 | 54.51 | 79.00 | 68.67 | 82.00 | 80.84 | 88.64 | 88.08 | 138 | 126 |
| c1 | 68.96 | 52.42 | 70.73 | 69.91 | 53.10 | 79.33 | 67.33 | 84.47 | 80.05 | 90.75 | 90.32 | 139 | 118 |
| c2, seed 1 | 70.12 | 55.08 | 71.42 | 70.52 | 55.49 | 80.67 | 72.00 | 84.49 | 84.05 | 90.50 | 90.17 | 155 | 127 |
| c2, seed 2 | 68.54 | 54.05 | 70.11 | 68.55 | 54.57 | 79.00 | 70.67 | 83.67 | 82.63 | 89.30 | 91.18 | 147 | 120 |
| c2, seed 3 | 65.99 | 53.68 | 67.25 | 67.05 | 53.91 | 76.00 | 71.00 | 82.35 | 80.91 | 88.06 | 89.24 | 134 | 115 |
| r07, seed 1 | 72.50 | 55.32 | 73.68 | 73.32 | 54.77 | 80.67 | 74.67 | 86.27 | 83.66 | 91.96 | 92.32 | 151 | 120 |
| r07, seed 2 | 72.72 | 56.37 | 74.02 | 73.72 | 56.11 | 81.33 | 74.00 | 86.80 | 84.38 | 92.02 | 91.55 | 164 | 129 |
| r07, seed 3 | 70.65 | 56.00 | 72.09 | 71.42 | 55.39 | 78.67 | 73.67 | 84.83 | 82.52 | 90.63 | 90.66 | 141 | 122 |

### Dev, 8-bit format

109 questions, of which 103 in 31 families count. n = 103, and 91 for success@10. No question
lost its target.

| System | nDCG@10 vectors | fused | decided | MRR@10 vectors | fused | Success@10 vectors | fused | R@20 vectors | fused | R@50 vectors | fused | Undecided vectors | fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 56.51 | 56.51 | 57.18 | 58.70 | 58.70 | 79.12 | 79.12 | 69.25 | 69.25 | 75.01 | 75.01 | 22 | 22 |
| base | 75.82 | 70.32 | 76.01 | 77.49 | 72.69 | 91.21 | 89.01 | 86.89 | 85.58 | 91.88 | 94.56 | 22 | 27 |
| c1 | 81.16 | 71.02 | 81.86 | 82.86 | 72.96 | 93.41 | 89.01 | 90.82 | 90.50 | 94.42 | 96.60 | 21 | 25 |
| c2, seed 1 | 81.51 | 73.16 | 82.06 | 83.53 | 74.68 | 93.41 | 92.31 | 89.37 | 89.63 | 93.56 | 94.48 | 28 | 32 |
| c2, seed 2 | 80.46 | 71.30 | 80.97 | 82.77 | 72.63 | 92.31 | 89.01 | 87.67 | 89.33 | 92.62 | 95.24 | 27 | 29 |
| c2, seed 3 | 76.53 | 72.34 | 76.98 | 78.32 | 74.33 | 92.31 | 90.11 | 87.79 | 88.82 | 91.54 | 94.56 | 20 | 29 |
| r07, seed 1 | 82.86 | 71.76 | 83.34 | 85.11 | 73.66 | 94.51 | 90.11 | 90.82 | 91.66 | 93.92 | 95.55 | 30 | 32 |
| r07, seed 2 | 82.09 | 73.96 | 82.53 | 85.11 | 75.58 | 92.31 | 92.31 | 88.17 | 89.09 | 93.39 | 94.37 | 24 | 29 |
| r07, seed 3 | 80.85 | 73.98 | 81.34 | 83.72 | 75.79 | 94.51 | 92.31 | 89.37 | 89.76 | 92.85 | 95.03 | 26 | 31 |

### Dev, full precision

The same questions as above. `similar` is harrier-oss-v1-270m, and `larger` is
Nemotron-3-Embed-1B.

| System | nDCG@10 vectors | fused | decided | MRR@10 vectors | fused | Success@10 vectors | fused | R@20 vectors | fused | R@50 vectors | fused | Undecided vectors | fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 56.51 | 56.51 | 57.18 | 58.70 | 58.70 | 79.12 | 79.12 | 69.25 | 69.25 | 75.01 | 75.01 | 22 | 22 |
| similar | 74.30 | 68.89 | 74.88 | 77.86 | 70.90 | 86.81 | 86.81 | 85.42 | 79.58 | 89.72 | 91.11 | 37 | 28 |
| larger | 85.68 | 74.41 | 85.89 | 86.73 | 76.38 | 97.80 | 91.21 | 94.79 | 93.39 | 97.53 | 97.56 | 38 | 27 |
| base | 75.73 | 70.45 | 75.91 | 77.58 | 72.56 | 90.11 | 89.01 | 87.33 | 85.58 | 91.88 | 94.80 | 22 | 27 |
| r07, seed 1 | 82.82 | 71.85 | 83.31 | 85.11 | 74.24 | 94.51 | 90.11 | 90.82 | 92.14 | 93.79 | 95.55 | 28 | 32 |
| r07, seed 2 | 81.95 | 73.93 | 82.39 | 85.09 | 75.57 | 92.31 | 92.31 | 88.41 | 89.04 | 93.39 | 94.37 | 23 | 27 |
| r07, seed 3 | 81.23 | 74.08 | 81.75 | 84.28 | 75.98 | 94.51 | 92.31 | 88.96 | 89.60 | 92.85 | 94.70 | 26 | 32 |
| projection | 76.02 | 70.53 | 76.27 | 77.69 | 73.13 | 91.21 | 89.01 | 87.30 | 88.62 | 91.23 | 94.38 | 23 | 28 |

### Public check, 8-bit format

104 topics of NTCIR-16 Data Search 2 with grades from people. n = 104. Only the graded datasets of a
topic are ranked. Success@10 isn't defined, because no topic was written for one dataset.

| System | nDCG@10 vectors | fused | decided | MRR@10 vectors | fused | R@20 vectors | fused | R@50 vectors | fused | Undecided vectors | fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 34.13 | 34.13 | 34.13 | 48.77 | 48.77 | 50.32 | 50.32 | 84.53 | 84.53 | 0 | 0 |
| base | 42.27 | 40.36 | 42.27 | 61.17 | 57.94 | 60.08 | 57.00 | 92.60 | 91.79 | 0 | 0 |
| r07, seed 1 | 51.35 | 45.03 | 51.35 | 67.05 | 61.61 | 67.51 | 60.02 | 93.95 | 90.93 | 0 | 0 |
| r07, seed 2 | 48.79 | 43.28 | 48.79 | 64.47 | 60.31 | 65.09 | 60.43 | 92.43 | 90.68 | 0 | 0 |
| r07, seed 3 | 51.43 | 46.22 | 51.43 | 67.80 | 63.63 | 68.22 | 60.52 | 93.71 | 92.42 | 0 | 0 |

## 4. Scores by language

All values are for the search by vectors. The language is that of the question: Traditional
Chinese (zh), English (en), Japanese (ja), or Chinese mixed with another language (mixed). No
interval was planned for a language, so a difference here is only a description. Section 2 has the
languages of the stages before.

### nDCG@10 of each model

| System | zh | en | ja | mixed |
| --- | ---: | ---: | ---: | ---: |
| **Test** | n = 199 | n = 48 | n = 30 | n = 22 |
| BM25 | 36.77 | 15.85 | 38.11 | 44.16 |
| base | 63.91 | 79.22 | 77.94 | 64.47 |
| c1 | 65.14 | 79.57 | 77.67 | 68.51 |
| c2, seed 1 | 68.09 | 72.17 | 80.46 | 69.98 |
| c2, seed 2 | 66.49 | 72.15 | 78.28 | 65.89 |
| c2, seed 3 | 63.07 | 72.40 | 77.01 | 63.34 |
| r07, seed 1 | 69.57 | 76.92 | 85.81 | 71.18 |
| r07, seed 2 | 68.57 | 82.95 | 81.60 | 75.87 |
| r07, seed 3 | 66.46 | 78.54 | 80.41 | 78.01 |
| **Dev, 8 bits** | n = 89 | n = 9 | – | n = 5 |
| BM25 | 61.02 | 12.96 | – | 54.66 |
| base | 76.24 | 75.04 | – | 69.76 |
| c1 | 80.69 | 85.45 | – | 81.81 |
| c2, seed 1 | 81.54 | 83.56 | – | 77.29 |
| c2, seed 2 | 80.26 | 80.66 | – | 83.66 |
| c2, seed 3 | 76.39 | 78.38 | – | 75.59 |
| r07, seed 1 | 83.22 | 79.06 | – | 83.32 |
| r07, seed 2 | 81.81 | 83.80 | – | 83.97 |
| r07, seed 3 | 81.19 | 79.97 | – | 76.22 |
| **Dev, full precision** | n = 89 | n = 9 | – | n = 5 |
| BM25 | 61.02 | 12.96 | – | 54.66 |
| similar | 75.35 | 65.34 | – | 71.74 |
| larger | 86.42 | 87.20 | – | 69.87 |
| base | 76.13 | 75.04 | – | 69.90 |
| r07, seed 1 | 83.17 | 79.06 | – | 83.19 |
| r07, seed 2 | 81.65 | 83.80 | – | 83.97 |
| r07, seed 3 | 81.64 | 79.97 | – | 76.22 |
| projection | 76.25 | 79.45 | – | 65.78 |
| **Public check** | – | n = 43 | n = 61 | – |
| BM25 | – | 31.08 | 36.28 | – |
| base | – | 40.49 | 43.53 | – |
| r07, seed 1 | – | 49.81 | 52.44 | – |
| r07, seed 2 | – | 46.34 | 50.52 | – |
| r07, seed 3 | – | 48.26 | 53.66 | – |
| **Validation, stage 5** | n = 131 | n = 31 | n = 20 | n = 13 |
| BM25 | 42.75 | 12.96 | 50.82 | 40.44 |
| base | 65.55 | 68.33 | 93.59 | 70.13 |
| r07, seed 1, epoch 2 | 70.54 | 69.27 | 91.89 | 83.50 |
| r07, seed 2, epoch 2 | 71.65 | 74.05 | 87.16 | 84.71 |
| r07, seed 3, epoch 2 | 70.24 | 70.62 | 86.62 | 83.37 |
| arm-r, seed 1, epoch 2 | 62.20 | 67.66 | 85.16 | 70.59 |
| arm-r, seed 2, epoch 2 | 66.83 | 70.43 | 90.05 | 74.09 |
| arm-r, seed 3, epoch 2 | 65.04 | 66.43 | 86.26 | 75.02 |
| ours-cut, seed 1, epoch 2 | 69.49 | 69.93 | 81.63 | 77.68 |
| ours-cut, seed 2, epoch 2 | 70.06 | 79.88 | 86.15 | 87.05 |
| ours-cut, seed 3, epoch 2 | 72.25 | 73.41 | 90.87 | 85.10 |
| other-negatives, seed 1, epoch 2 | 70.70 | 62.69 | 86.92 | 80.73 |
| other-negatives, seed 2, epoch 2 | 72.49 | 72.82 | 84.74 | 79.86 |
| other-negatives, seed 3, epoch 2 | 71.40 | 73.59 | 84.40 | 86.80 |
| people-only, seed 1, epoch 2 | 72.77 | 72.14 | 88.81 | 80.45 |
| people-only, seed 2, epoch 2 | 71.21 | 71.75 | 89.59 | 80.12 |
| people-only, seed 3, epoch 2 | 71.65 | 77.59 | 90.83 | 80.93 |
| 192-tokens, seed 1, epoch 2 | 68.46 | 65.87 | 85.45 | 83.22 |
| 192-tokens, seed 2, epoch 2 | 67.78 | 71.18 | 87.03 | 82.33 |
| 192-tokens, seed 3, epoch 2 | 69.09 | 73.13 | 84.66 | 79.96 |

### All metrics, as the mean of the seeds

*n* is the number of questions behind all metrics except success@10, which has its own. The
rows with *all* are the means that the report uses.

| Set | Language | n | System | nDCG@10 | MRR@10 | n for success@10 | Success@10 | R@20 | R@50 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Test | all | 299 | BM25 | 34.09 | 35.24 | 300 | 43.67 | 48.27 | 54.70 |
| Test | all | 299 | base | 67.82 | 69.60 | 300 | 79.00 | 82.00 | 88.64 |
| Test | all | 299 | c1 | 68.96 | 69.91 | 300 | 79.33 | 84.47 | 90.75 |
| Test | all | 299 | c2 | 68.22 | 68.71 | 300 | 78.56 | 83.50 | 89.29 |
| Test | all | 299 | r07 | 71.96 | 72.82 | 300 | 80.22 | 85.97 | 91.54 |
| Test | zh | 199 | BM25 | 36.77 | 37.98 | 200 | 46.50 | 51.44 | 57.58 |
| Test | zh | 199 | base | 63.91 | 65.87 | 200 | 73.50 | 77.82 | 86.50 |
| Test | zh | 199 | c1 | 65.14 | 65.46 | 200 | 75.50 | 80.45 | 87.61 |
| Test | zh | 199 | c2 | 65.88 | 66.36 | 200 | 74.50 | 81.41 | 87.33 |
| Test | zh | 199 | r07 | 68.20 | 68.90 | 200 | 75.67 | 82.40 | 88.88 |
| Test | en | 48 | BM25 | 15.85 | 16.27 | 48 | 22.92 | 23.45 | 25.78 |
| Test | en | 48 | base | 79.22 | 79.71 | 48 | 91.67 | 94.62 | 95.83 |
| Test | en | 48 | c1 | 79.57 | 81.88 | 48 | 85.42 | 94.01 | 95.83 |
| Test | en | 48 | c2 | 72.24 | 71.69 | 48 | 84.03 | 87.04 | 91.60 |
| Test | en | 48 | r07 | 79.47 | 79.18 | 48 | 88.19 | 93.07 | 94.79 |
| Test | ja | 30 | BM25 | 38.11 | 37.57 | 30 | 53.33 | 57.33 | 71.95 |
| Test | ja | 30 | base | 77.94 | 80.79 | 30 | 93.33 | 88.53 | 95.17 |
| Test | ja | 30 | c1 | 77.67 | 80.57 | 30 | 93.33 | 95.56 | 100.00 |
| Test | ja | 30 | c2 | 78.58 | 80.12 | 30 | 95.56 | 93.33 | 99.60 |
| Test | ja | 30 | r07 | 82.61 | 85.88 | 30 | 92.22 | 94.46 | 100.00 |
| Test | mixed | 22 | BM25 | 44.16 | 48.64 | 22 | 50.00 | 61.36 | 68.18 |
| Test | mixed | 22 | base | 64.47 | 66.06 | 22 | 81.82 | 83.33 | 83.33 |
| Test | mixed | 22 | c1 | 68.51 | 69.47 | 22 | 81.82 | 84.85 | 95.45 |
| Test | mixed | 22 | c2 | 66.40 | 67.84 | 22 | 80.30 | 81.31 | 87.88 |
| Test | mixed | 22 | r07 | 75.02 | 76.61 | 22 | 87.88 | 91.16 | 96.97 |
| Dev, 8 bits | all | 103 | BM25 | 56.51 | 58.70 | 91 | 79.12 | 69.25 | 75.01 |
| Dev, 8 bits | all | 103 | base | 75.82 | 77.49 | 91 | 91.21 | 86.89 | 91.88 |
| Dev, 8 bits | all | 103 | c1 | 81.16 | 82.86 | 91 | 93.41 | 90.82 | 94.42 |
| Dev, 8 bits | all | 103 | c2 | 79.50 | 81.54 | 91 | 92.67 | 88.27 | 92.57 |
| Dev, 8 bits | all | 103 | r07 | 81.93 | 84.65 | 91 | 93.77 | 89.45 | 93.39 |
| Dev, 8 bits | zh | 89 | BM25 | 61.02 | 63.41 | 80 | 81.25 | 72.94 | 78.10 |
| Dev, 8 bits | zh | 89 | base | 76.24 | 77.94 | 80 | 90.00 | 86.32 | 91.44 |
| Dev, 8 bits | zh | 89 | c1 | 80.69 | 82.41 | 80 | 92.50 | 90.59 | 93.82 |
| Dev, 8 bits | zh | 89 | c2 | 79.40 | 81.85 | 80 | 91.67 | 87.33 | 91.50 |
| Dev, 8 bits | zh | 89 | r07 | 82.07 | 85.32 | 80 | 92.92 | 88.48 | 92.35 |
| Dev, 8 bits | en | 9 | BM25 | 12.96 | 7.72 | 7 | 42.86 | 40.74 | 44.44 |
| Dev, 8 bits | en | 9 | base | 75.04 | 77.16 | 7 | 100.00 | 96.30 | 100.00 |
| Dev, 8 bits | en | 9 | c1 | 85.45 | 85.19 | 7 | 100.00 | 96.30 | 100.00 |
| Dev, 8 bits | en | 9 | c2 | 80.87 | 79.94 | 7 | 100.00 | 97.53 | 100.00 |
| Dev, 8 bits | en | 9 | r07 | 80.94 | 79.63 | 7 | 100.00 | 98.77 | 100.00 |
| Dev, 8 bits | mixed | 5 | BM25 | 54.66 | 66.67 | 4 | 100.00 | 55.00 | 75.00 |
| Dev, 8 bits | mixed | 5 | base | 69.76 | 70.00 | 4 | 100.00 | 80.00 | 85.00 |
| Dev, 8 bits | mixed | 5 | c1 | 81.81 | 86.67 | 4 | 100.00 | 85.00 | 95.00 |
| Dev, 8 bits | mixed | 5 | c2 | 78.85 | 78.89 | 4 | 100.00 | 88.33 | 98.33 |
| Dev, 8 bits | mixed | 5 | r07 | 81.17 | 81.67 | 4 | 100.00 | 90.00 | 100.00 |
| Dev, full precision | all | 103 | BM25 | 56.51 | 58.70 | 91 | 79.12 | 69.25 | 75.01 |
| Dev, full precision | all | 103 | similar | 74.30 | 77.86 | 91 | 86.81 | 85.42 | 89.72 |
| Dev, full precision | all | 103 | larger | 85.68 | 86.73 | 91 | 97.80 | 94.79 | 97.53 |
| Dev, full precision | all | 103 | base | 75.73 | 77.58 | 91 | 90.11 | 87.33 | 91.88 |
| Dev, full precision | all | 103 | r07 | 82.00 | 84.83 | 91 | 93.77 | 89.40 | 93.34 |
| Dev, full precision | all | 103 | projection | 76.02 | 77.69 | 91 | 91.21 | 87.30 | 91.23 |
| Dev, full precision | zh | 89 | BM25 | 61.02 | 63.41 | 80 | 81.25 | 72.94 | 78.10 |
| Dev, full precision | zh | 89 | similar | 75.35 | 79.25 | 80 | 86.25 | 85.85 | 89.70 |
| Dev, full precision | zh | 89 | larger | 86.42 | 87.92 | 80 | 97.50 | 94.91 | 97.51 |
| Dev, full precision | zh | 89 | base | 76.13 | 78.02 | 80 | 88.75 | 86.83 | 91.44 |
| Dev, full precision | zh | 89 | r07 | 82.15 | 85.53 | 80 | 92.92 | 88.51 | 92.30 |
| Dev, full precision | zh | 89 | projection | 76.25 | 77.73 | 80 | 91.25 | 86.52 | 90.41 |
| Dev, full precision | en | 9 | BM25 | 12.96 | 7.72 | 7 | 42.86 | 40.74 | 44.44 |
| Dev, full precision | en | 9 | similar | 65.34 | 66.67 | 7 | 85.71 | 81.48 | 92.59 |
| Dev, full precision | en | 9 | larger | 87.20 | 87.04 | 7 | 100.00 | 96.30 | 96.30 |
| Dev, full precision | en | 9 | base | 75.04 | 77.16 | 7 | 100.00 | 96.30 | 100.00 |
| Dev, full precision | en | 9 | r07 | 80.94 | 79.63 | 7 | 100.00 | 98.77 | 100.00 |
| Dev, full precision | en | 9 | projection | 79.45 | 79.37 | 7 | 100.00 | 96.30 | 100.00 |
| Dev, full precision | mixed | 5 | BM25 | 54.66 | 66.67 | 4 | 100.00 | 55.00 | 75.00 |
| Dev, full precision | mixed | 5 | similar | 71.74 | 73.33 | 4 | 100.00 | 85.00 | 85.00 |
| Dev, full precision | mixed | 5 | larger | 69.87 | 65.00 | 4 | 100.00 | 90.00 | 100.00 |
| Dev, full precision | mixed | 5 | base | 69.90 | 70.67 | 4 | 100.00 | 80.00 | 85.00 |
| Dev, full precision | mixed | 5 | r07 | 81.13 | 81.67 | 4 | 100.00 | 88.33 | 100.00 |
| Dev, full precision | mixed | 5 | projection | 65.78 | 74.00 | 4 | 75.00 | 85.00 | 90.00 |
| Public check | all | 104 | BM25 | 34.13 | 48.77 | – | – | 50.32 | 84.53 |
| Public check | all | 104 | base | 42.27 | 61.17 | – | – | 60.08 | 92.60 |
| Public check | all | 104 | r07 | 50.53 | 66.44 | – | – | 66.94 | 93.36 |
| Public check | en | 43 | BM25 | 31.08 | 43.95 | – | – | 49.53 | 79.43 |
| Public check | en | 43 | base | 40.49 | 55.84 | – | – | 67.26 | 90.15 |
| Public check | en | 43 | r07 | 48.14 | 59.67 | – | – | 69.95 | 91.28 |
| Public check | ja | 61 | BM25 | 36.28 | 52.16 | – | – | 50.87 | 88.12 |
| Public check | ja | 61 | base | 43.53 | 64.93 | – | – | 55.02 | 94.32 |
| Public check | ja | 61 | r07 | 52.21 | 71.21 | – | – | 64.81 | 94.83 |
| Validation, stage 5 | all | 195 | BM25 | 38.69 | 39.42 | 196 | 46.94 | 50.11 | 55.26 |
| Validation, stage 5 | all | 195 | base | 69.17 | 73.57 | 196 | 79.08 | 81.79 | 88.39 |
| Validation, stage 5 | all | 195 | r07 | 73.58 | 76.43 | 196 | 81.80 | 85.40 | 92.35 |
| Validation, stage 5 | all | 195 | arm-r | 68.12 | 70.33 | 196 | 80.44 | 82.14 | 88.92 |
| Validation, stage 5 | all | 195 | ours-cut | 73.65 | 75.86 | 196 | 82.14 | 85.06 | 90.96 |
| Validation, stage 5 | all | 195 | other-negatives | 73.39 | 75.91 | 196 | 81.97 | 86.17 | 92.72 |
| Validation, stage 5 | all | 195 | people-only | 74.59 | 77.31 | 196 | 84.18 | 86.79 | 92.12 |
| Validation, stage 5 | all | 195 | 192-tokens | 71.36 | 73.98 | 196 | 80.78 | 83.96 | 90.32 |
| Validation, stage 5 | zh | 131 | BM25 | 42.75 | 43.86 | 132 | 50.76 | 54.53 | 59.35 |
| Validation, stage 5 | zh | 131 | base | 65.55 | 70.80 | 132 | 75.76 | 80.09 | 86.16 |
| Validation, stage 5 | zh | 131 | r07 | 70.81 | 74.29 | 132 | 78.28 | 83.25 | 91.83 |
| Validation, stage 5 | zh | 131 | arm-r | 64.69 | 67.15 | 132 | 77.02 | 79.85 | 86.87 |
| Validation, stage 5 | zh | 131 | ours-cut | 70.60 | 73.63 | 132 | 79.04 | 82.79 | 89.93 |
| Validation, stage 5 | zh | 131 | other-negatives | 71.53 | 74.52 | 132 | 79.55 | 84.26 | 91.88 |
| Validation, stage 5 | zh | 131 | people-only | 71.88 | 75.04 | 132 | 80.81 | 84.99 | 90.97 |
| Validation, stage 5 | zh | 131 | 192-tokens | 68.44 | 71.90 | 132 | 77.02 | 81.50 | 89.57 |
| Validation, stage 5 | en | 31 | BM25 | 12.96 | 12.90 | 31 | 16.13 | 17.74 | 22.58 |
| Validation, stage 5 | en | 31 | base | 68.33 | 71.61 | 31 | 80.65 | 81.13 | 91.06 |
| Validation, stage 5 | en | 31 | r07 | 71.31 | 73.16 | 31 | 82.80 | 85.72 | 89.87 |
| Validation, stage 5 | en | 31 | arm-r | 68.18 | 72.22 | 31 | 80.65 | 80.68 | 88.82 |
| Validation, stage 5 | en | 31 | ours-cut | 74.41 | 74.74 | 31 | 82.80 | 84.23 | 89.18 |
| Validation, stage 5 | en | 31 | other-negatives | 69.70 | 71.08 | 31 | 79.57 | 85.64 | 91.78 |
| Validation, stage 5 | en | 31 | people-only | 73.82 | 75.19 | 31 | 88.17 | 86.90 | 91.24 |
| Validation, stage 5 | en | 31 | 192-tokens | 70.06 | 71.97 | 31 | 81.72 | 83.51 | 87.19 |
| Validation, stage 5 | ja | 20 | BM25 | 50.82 | 50.84 | 20 | 70.00 | 71.39 | 82.50 |
| Validation, stage 5 | ja | 20 | base | 93.59 | 97.50 | 20 | 100.00 | 95.83 | 97.50 |
| Validation, stage 5 | ja | 20 | r07 | 88.56 | 89.86 | 20 | 100.00 | 96.57 | 97.50 |
| Validation, stage 5 | ja | 20 | arm-r | 87.16 | 87.36 | 20 | 100.00 | 95.28 | 96.94 |
| Validation, stage 5 | ja | 20 | ours-cut | 86.22 | 86.86 | 20 | 98.33 | 96.94 | 97.50 |
| Validation, stage 5 | ja | 20 | other-negatives | 85.36 | 87.64 | 20 | 100.00 | 97.59 | 100.00 |
| Validation, stage 5 | ja | 20 | people-only | 89.74 | 92.50 | 20 | 100.00 | 96.94 | 97.50 |
| Validation, stage 5 | ja | 20 | 192-tokens | 85.71 | 85.61 | 20 | 100.00 | 96.20 | 97.50 |
| Validation, stage 5 | mixed | 13 | BM25 | 40.44 | 40.38 | 13 | 46.15 | 50.00 | 50.00 |
| Validation, stage 5 | mixed | 13 | base | 70.13 | 69.30 | 13 | 76.92 | 78.85 | 90.38 |
| Validation, stage 5 | mixed | 13 | r07 | 83.86 | 85.19 | 13 | 87.18 | 89.10 | 95.51 |
| Validation, stage 5 | mixed | 13 | arm-r | 73.23 | 71.61 | 13 | 84.62 | 88.46 | 97.44 |
| Validation, stage 5 | mixed | 13 | ours-cut | 83.28 | 84.19 | 13 | 87.18 | 91.67 | 95.51 |
| Validation, stage 5 | mixed | 13 | other-negatives | 82.46 | 83.38 | 13 | 84.62 | 89.10 | 92.31 |
| Validation, stage 5 | mixed | 13 | people-only | 80.50 | 81.84 | 13 | 84.62 | 89.10 | 97.44 |
| Validation, stage 5 | mixed | 13 | 192-tokens | 81.84 | 81.84 | 13 | 87.18 | 91.03 | 94.23 |

## 5. Comparisons

A lead is that of the second system over the first one in nDCG@10. The seeds of a recipe are
averaged for each question. The intervals come from 10,000 bootstrap samples of whole
families. Only the search by vectors has a p-value. Holm's method corrects the 11 comparisons
with baselines together, and the 4 ablations together. The primary comparison is alone in its
group.

| Group | Set | Comparison | n | Families | Vectors | p | p after Holm | Fused | Decided |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| primary | Test | r07 over base | 299 | 150 | +4.14 [+1.84, +6.38] | 0.0008 | 0.0008 | +1.93 [+0.24, +3.67] | +4.02 [+1.77, +6.26] |
| baselines | Test | r07 over BM25 | 299 | 150 | +37.87 [+32.64, +43.13] | 0.0002 | 0.0022 | +21.81 [+19.02, +24.63] | +38.37 [+33.06, +43.67] |
| baselines | Test | r07 over c1 | 299 | 150 | +2.99 [+0.82, +5.24] | 0.0060 | 0.0360 | +3.48 [+1.96, +4.95] | +2.53 [+0.33, +4.76] |
| baselines | Test | r07 over c2 | 299 | 150 | +3.74 [+2.37, +5.19] | 0.0002 | 0.0022 | +1.63 [+0.64, +2.70] | +3.67 [+2.29, +5.16] |
| baselines | Dev, 8 bits | r07 over base | 103 | 31 | +6.11 [+0.62, +11.61] | 0.0286 | 0.0900 | +2.91 [+0.15, +6.06] | +6.40 [+0.90, +11.85] |
| baselines | Dev, 8 bits | r07 over BM25 | 103 | 31 | +25.42 [+16.20, +35.36] | 0.0002 | 0.0022 | +16.72 [+11.63, +21.67] | +25.23 [+15.84, +35.33] |
| baselines | Dev, 8 bits | r07 over c1 | 103 | 31 | +0.77 [−2.20, +3.82] | 0.6379 | 0.6379 | +2.22 [+0.45, +4.21] | +0.54 [−2.63, +3.70] |
| baselines | Dev, 8 bits | r07 over c2 | 103 | 31 | +2.43 [+0.30, +4.86] | 0.0198 | 0.0900 | +0.97 [+0.03, +2.21] | +2.40 [+0.27, +4.83] |
| baselines | Dev, full precision | r07 over similar | 103 | 31 | +7.70 [+1.01, +15.79] | 0.0180 | 0.0900 | +4.40 [+1.88, +7.44] | +7.60 [+0.91, +15.86] |
| baselines | Dev, full precision | r07 over larger | 103 | 31 | −3.69 [−9.09, +1.98] | 0.1894 | 0.3788 | −1.13 [−4.65, +2.54] | −3.41 [−8.82, +2.30] |
| baselines | Dev, full precision | r07 over projection | 103 | 31 | +5.98 [+1.94, +10.24] | 0.0028 | 0.0196 | +2.76 [+0.35, +5.75] | +6.21 [+2.16, +10.43] |
| baselines | Public check | r07 over base | 104 | 104 | +8.25 [+4.20, +12.20] | 0.0002 | 0.0022 | +4.49 [+2.41, +6.59] | +8.25 [+4.20, +12.20] |
| ablations | Validation, stage 5 | ours-cut over arm-r | 195 | 98 | +5.53 [+3.12, +8.09] | 0.0002 | 0.0008 | +1.10 [−0.45, +2.70] | +5.24 [+2.79, +7.81] |
| ablations | Validation, stage 5 | other-negatives over r07 | 195 | 98 | −0.19 [−1.75, +1.36] | 0.8045 | 0.8045 | −0.06 [−1.12, +1.08] | +0.27 [−1.28, +1.80] |
| ablations | Validation, stage 5 | people-only over r07 | 195 | 98 | +1.01 [−0.98, +2.89] | 0.2984 | 0.5967 | +0.30 [−0.89, +1.42] | +0.52 [−1.54, +2.43] |
| ablations | Validation, stage 5 | 192-tokens over r07 | 195 | 98 | −2.22 [−3.31, −1.14] | 0.0002 | 0.0008 | −0.31 [−0.98, +0.35] | −2.15 [−3.24, −1.10] |

The comparisons of stage 3 only choose the recipe. They support no claim and are in no group of
Holm's method, so they stand here without a p-value. The first of them decided.

| Grades | Comparison | n | Families | Vectors | Fused | Decided |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| at that time | r07 over c2 | 195 | 98 | +3.95 [+1.81, +6.18] | +1.42 [+0.39, +2.46] | +3.63 [+1.48, +5.86] |
| at that time | c2 over base | 195 | 98 | +0.49 [−3.25, +4.65] | +0.73 [−1.47, +2.97] | +1.38 [−2.31, +5.47] |
| at that time | r07 over base | 195 | 98 | +4.44 [+1.32, +7.89] | +2.15 [+0.14, +4.20] | +5.01 [+1.90, +8.49] |
| final | r07 over c2 | 195 | 98 | +3.79 [+1.71, +5.95] | +1.31 [+0.33, +2.29] | +3.43 [+1.39, +5.58] |
| final | c2 over base | 195 | 98 | +0.47 [−3.21, +4.58] | +0.80 [−1.31, +3.00] | +1.31 [−2.34, +5.32] |
| final | r07 over base | 195 | 98 | +4.26 [+1.23, +7.57] | +2.11 [+0.18, +4.09] | +4.74 [+1.71, +8.07] |

## 6. Questions with and without a word of the title

The Chinese and mixed questions of the test set, split by `embedding.title_words`: 134 questions
share no important word with the title of the dataset that they were written for (133 have a
score), and 88 share at least one (88 have a score). The other 78 questions are in English and
Japanese. The program doesn't split them, so their means follow from the means of all questions.
The values are nDCG@10.

| System | No word: vectors | No word: fused | A word: vectors | A word: fused | English and Japanese: vectors | English and Japanese: fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 11.54 | 11.54 | 76.76 | 76.76 | 24.41 | 24.41 |
| base | 47.91 | 30.36 | 88.23 | 88.79 | 78.73 | 54.93 |
| c1 | 50.14 | 29.27 | 88.65 | 87.62 | 78.84 | 52.17 |
| c2, seed 1 | 53.65 | 33.17 | 90.38 | 89.01 | 75.35 | 54.16 |
| c2, seed 2 | 51.22 | 31.50 | 89.41 | 88.15 | 74.51 | 54.03 |
| c2, seed 3 | 47.55 | 31.34 | 86.60 | 88.84 | 74.18 | 52.11 |
| r07, seed 1 | 56.30 | 34.21 | 90.03 | 89.15 | 80.34 | 53.15 |
| r07, seed 2 | 55.42 | 34.07 | 90.26 | 88.22 | 82.43 | 58.46 |
| r07, seed 3 | 52.59 | 33.71 | 90.31 | 89.58 | 79.26 | 56.11 |

## 7. Where the gain on the test set comes from

The lead of r07 over the base in nDCG@10, by vectors, as the mean of three seeds. These groups
are exploratory. They have no p-value and no interval. Each family has one question of each
writer.

| Group | Questions | Families | Lead |
| --- | ---: | ---: | ---: |
| Questions that Claude wrote | 149 | 149 | +3.40 |
| Questions that Codex wrote | 150 | 150 | +4.88 |
| The target has one chunk | 124 | 62 | −0.25 |
| The target has several chunks | 175 | 88 | +7.25 |
| All questions, each project counts the same | 299 | 150 | +4.35 |
| Without the project with the most questions | 253 | 127 | +3.92 |

## 8. The choices of the search with the final grades

This is exploratory. The table shows what each stage kept, with the best recipe first.

| Stage | Kept with the grades of that time | Would be kept with the final grades | Other recipes |
| --- | --- | --- | --- |
| 1 | r06, r05, r07, r08 | r05, r06, r08, r07 | no |
| 2 | r07 | r07 | no |
| 3 | r07 | r07 | no |

## 9. Openings of the question sets

Every start of `embedding.finals run` from the journals, in UTC on 2026-12-28. Each file needs two
starts: the first one writes the rankings, and after the grading the second one scores them.
*Opening* is the real run. *Rehearsal* is the full rehearsal in another clone, in which the
validation set took the place of the test set. There was one rehearsal, no start was repeated,
and the test set was opened and scored once.

| Run | Set | Result | First start | Rankings written | Second start | Scoring began | Score written |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Opening | dev | `dev.json` | 12:39:30 | 12:44:42 | 13:02:38 | 13:02:46 | 13:02:55 |
| Opening | dev | `dev-fp32.json` | 12:45:10 | 12:49:23 | 13:03:23 | 13:03:31 | 13:03:39 |
| Opening | public | `public.json` | 12:49:32 | 12:50:25 | 12:52:54 | 12:52:57 | 12:53:00 |
| Rehearsal | public | `public.json` | 12:55:32 | 12:56:29 | 12:56:37 | 12:56:40 | 12:56:43 |
| Rehearsal | dev | `dev.json` | 13:03:59 | 13:06:21 | 13:11:29 | 13:11:37 | 13:11:48 |
| Rehearsal | dev | `dev-fp32.json` | 13:06:47 | 13:11:18 | 13:12:19 | 13:12:27 | 13:12:36 |
| Rehearsal | validation | `test.json` | 13:12:48 | 13:31:48 | 13:33:11 | 13:33:20 | 13:33:32 |
| Opening | test | `test.json` | 13:37:47 | 13:43:07 | 14:25:52 | 14:26:04 | 14:26:19 |

## 10. Files

The SHA-256 of the result files behind these tables. The files stay private. The hashes of all
models, question sets and inputs are in [`embedding/final.toml`](../embedding/final.toml) and
[`embedding/round2.toml`](../embedding/round2.toml).

| File | SHA-256 |
| --- | --- |
| `test.json` | `840f38bc1a27c51d52fb006f8aab57bcd79b16f480a786a0cd9566cc62e13f2d` |
| `dev.json` | `686ac18e7d6c68699b95ef318256028cf9d3878747904798c92d6dba10879f9d` |
| `dev-fp32.json` | `851136b1d79e35ea3f82e81eb747dcd8932c1d2ba239119573cc6bac58b1bdeb` |
| `public.json` | `2d803c038a4c2bc7646b38799b2bc806f07d7546e4881825fffbb9153c5b9e17` |
| `stage-1.json` | `bdc7305877b974b9c388dac2a32cbcb3155fca9dd1d1aafd546ae7613d042292` |
| `stage-2.json` | `5f1b8a7743d39a9c5a3ab3c172017604b0bbb4763f2f4bf5c220fe8737c1a1c7` |
| `stage-3.json` | `dbcff7823ccbb6a772ba242c7fed233fc4a55641175466c04e76e1a6b2ff9020` |
| `projection-86f151016547.json` | `adb698a5553fffd2bcf9b16be39f04a6d7eaf63282c8f2f0b01d84135cf5f9dd` |
| `stage-5.json` | `d0603e6a89cee392e9a4226be28bb79d3c7b3edf5580fd0b555af2a73bcc1649` |
| `embedding/final.toml` | `6654cc4a027610852b45022af0681810fc314d76dcadb8333afad1ff7c73488e` |
| Scoring code | `f53124e1b03330d2c2dc7d69a0ff919e0e2d8e7e77c14e247c5900c1ffde0953` |
