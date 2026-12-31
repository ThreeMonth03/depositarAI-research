# Second round of the embedding study: does fine-tuning improve the search?

This is the final report of [#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26).
The [protocol](../docs/PROTOCOL.md) fixed the plan before the first training run. Its last
section lists every later change, and [this page](#what-we-changed-and-when) has the main ones.
All runs and scores are in [a file of their own](embedding-second-round-tables.md), and the model
has a [model card](../embedding/bv5/MODEL_CARD.md).

## The answer

**The question.** An open data catalog is searched with a small multilingual text encoder.
Does fine-tuning this encoder on public data improve the search for datasets? If so, which
part of the recipe causes it?

**The result.** On 300 sealed test questions, the fine-tuned recipe r07 ranks better than the
unchanged base model, by **4.14 points of nDCG@10** (95% interval 1.84 to 6.38, p = 0.0008).
The base has 67.82 and r07 has 71.96. For one of the 300 questions, no relevant dataset is known,
so 299 questions in 150 groups count. nDCG@10 says how good the order of the first ten results is:
100 is the best possible order, and 0 means that none of the ten is relevant. One point is one
hundredth of this scale.

This was the only primary test of the study. It was fixed before anybody opened the test set,
and the test set was scored once. Without the results on which the judges couldn't decide,
the lead is 4.02 points (1.77 to 6.26), so the direction is the same.

The study supports this sentence and no wider one: **fine-tuning improves vector search on new
questions that language models wrote from catalog records and graded.**

**Which part of the recipe.** These are secondary results on the validation set. Two changes made
a clear difference. With our training data, r07 is 5.53 points better than with as many pairs from
ready-made question sets (3.12 to 8.09). With training documents cut at 192 instead of 384 tokens,
it is 2.22 points worse (1.14 to 3.31). Two other changes made no clear difference: adding a wrong
document for each query (interval −1.75 to 1.36), and leaving out the pairs whose query is only a
title or a list of tags (interval −0.98 to 2.89).

**What this doesn't show:**

- **That people would see the gain.** Language models wrote the questions and graded the
  results. No person has graded the questions of this study.
- **That the product gets better.** The study tested the search by vectors, a keyword search, and
  both with equal weight. The product also sorts the results again with a second model, which the
  study left out. On 2026-12-29, after this report,
  [product issue #698](https://github.com/ThreeMonth03/depositarAI/issues/698) compared both models
  in the whole search. There, r07 was slightly worse, perhaps by chance: −0.0046 [−0.0418, +0.0286] for nDCG@10 from 0 to 1,
  and 73 instead of 75 of 75 known datasets in the first ten. So the product keeps the base model.
  The [model card](../embedding/bv5/MODEL_CARD.md#in-the-whole-search-of-the-product) has the table.
- **That every kind of question gains.** The lead is close to zero for English questions and for
  short records. Neither group was tested. The next section has all results of this kind.

## What speaks against the model

| Finding | Numbers |
| --- | --- |
| **English questions: almost no change** on the test set, not tested | nDCG@10 is 79.22 for the base and 79.47 for r07 (n = 48). The three trainings of r07 have 76.92, 82.95 and 78.54. The share of questions whose own dataset is in the first ten fell from 91.67% to 88.19%. |
| **Records with one text part: almost no change,** not tested | −0.25 points (n = 124). Records that are long enough to be split have +7.25 (n = 175). |
| **The fusion with keyword search is far below the vectors alone,** for every model | r07 has 71.96 without and 55.90 with the fusion, and the base 67.82 and 53.97 (n = 299). After the fusion, the lead of r07 is 1.93 points (0.24 to 3.67). |
| **No clear difference to the base on dev,** the older question set | +6.11 points (0.62 to 11.61, n = 103), p = 0.0900 after the correction for several tests. |
| **No clear difference to C1 on dev.** C1 is the model of the first round | +0.77 points (−2.20 to 3.82, n = 103), p = 0.6379 after the correction. On the test set, r07 has a gain of 2.99 (0.82 to 5.24, n = 299), p = 0.0360. |
| **A larger ready-made model has a higher score on dev,** without a clear difference | Nemotron-3-Embed-1B has 85.68 without any training on our data, and r07 has 82.00: −3.69 points (−9.09 to 1.98, n = 103), p = 0.3788 after the correction. The model has about four times as many parameters. |
| **More training pairs didn't raise the score,** exploratory | Five recipes were trained with 5,000 and with all 14,514 pairs, once each. All five scored lower on the validation set with all pairs, by 1.25 to 2.61 points (n = 195, final grades). Four of them had been picked for a high score with 5,000 pairs, so a part of the fall was to be expected. |
| **The recipe of the first round is close to the base on the test set,** exploratory | With the new data, its mean is 68.22, and the base has 67.82 (n = 299). One of its three trainings is below the base. |
| **The choice of r07 was close** | After the first stage, the recipe in fourth place was kept, and the fifth was 0.09 points behind it. |

## Words and names

- **Vector search.** An encoder turns a text into a list of numbers, its vector. The search
  ranks the datasets by how close their vectors are to that of the question. The product
  splits a long record into **chunks**, and a dataset counts with its best chunk.
- **Base.** The text encoder of [EmbeddingGemma 2](https://arxiv.org/abs/2610.37364) with 270
  million parameters, as the product uses it.
- **BM25** is a classic keyword search. **Fused** means that its ranking and that of the
  vectors are combined with equal weight, by
  [reciprocal rank fusion](https://doi.org/10.1145/1571941.1572114).
- **Hard negative.** A wrong document that looks right. In training, it is shown next to the
  right one.
- **Recipe and seed.** A recipe is a set of training settings. A seed is the number that
  starts the random choices of one training: the order of the pairs, and the choice of hard
  negatives. `r07` is the seventh of 16 random recipes. It was trained with three seeds, and
  its scores are averaged for each question.
- **C1** is the model of the first round. The **C2 recipe** is the last recipe of that round
  (C2-chunk), trained again on the new data with three seeds.
- **Family.** A group of questions with the same intent or the same target dataset.
- **Interval.** All intervals are 95% intervals from 10,000
  [bootstrap](https://doi.org/10.1214/ss/1177013815) samples of whole families.
- **Gain, loss, no clear difference.** A secondary comparison is a *gain* or a *loss* only if its
  p-value is below 0.05 after [Holm's correction](https://www.jstor.org/stable/4615733) for several
  tests. Everything else is *no clear difference*, always with its interval. The intervals aren't
  corrected, so one can lie above zero without a clear difference. The protocol calls this "not
  measured". It never means "no effect".
- **Exploratory.** Not in the plan from the start, or decided after results were known. It can't
  support a claim.

## The comparisons

| Set | r07 against | r07 | Other | Lead in points | n | p | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Test** | **Base (primary)** | **71.96** | **67.82** | **+4.14 [1.84, 6.38]** | **299** | **0.0008** | **Gain** |
| Test | BM25 | 71.96 | 34.09 | +37.87 [32.64, 43.13] | 299 | 0.0022 | Gain |
| Test | C1 | 71.96 | 68.96 | +2.99 [0.82, 5.24] | 299 | 0.0360 | Gain |
| Test | C2 recipe | 71.96 | 68.22 | +3.74 [2.37, 5.19] | 299 | 0.0022 | Gain |
| Dev | Base | 81.93 | 75.82 | +6.11 [0.62, 11.61] | 103 | 0.0900 | No clear difference |
| Dev | BM25 | 81.93 | 56.51 | +25.42 [16.20, 35.36] | 103 | 0.0022 | Gain |
| Dev | C1 | 81.93 | 81.16 | +0.77 [−2.20, 3.82] | 103 | 0.6379 | No clear difference |
| Dev | C2 recipe | 81.93 | 79.50 | +2.43 [0.30, 4.86] | 103 | 0.0900 | No clear difference |
| Dev, full precision | Encoder of similar size | 82.00 | 74.30 | +7.70 [1.01, 15.79] | 103 | 0.0900 | No clear difference |
| Dev, full precision | Larger encoder | 82.00 | 85.68 | −3.69 [−9.09, 1.98] | 103 | 0.3788 | No clear difference |
| Dev, full precision | Projection | 82.00 | 76.02 | +5.98 [1.94, 10.24] | 103 | 0.0196 | Gain |
| Public check | Base | 50.53 | 42.27 | +8.25 [4.20, 12.20] | 104 | 0.0022 | Gain |

- The p-value of the primary test is raw. Holm's method corrects the other 11 comparisons
  together, and the four ablations further below in a group of their own. Before the correction, p
  was 0.0286 for the base on dev.
- Models are compared in the 8-bit format of the product. The two other encoders and the
  projection have no such format, so they and r07 were compared in full precision.
- The encoder of similar size is
  [harrier-oss-v1-270m](https://huggingface.co/microsoft/harrier-oss-v1-270m), and the larger
  one is [Nemotron-3-Embed-1B](https://arxiv.org/abs/2612.02850) with 1.14 billion parameters.
  Both were picked by origin, licence, size and published scores, not by a score on our
  questions.
- The projection is the cheapest baseline: one matrix, trained on the frozen vectors of the
  base with the same pairs. It stays near the base, which has 75.73 in full precision.
- Dev and test don't contradict each other: no lead has another sign on the other set.
- C1 is 5.34 points above the base on dev and 1.15 above it on the test set. This is exploratory.
  In the first round, dev had also chosen the checkpoint of C1. That is one reason why dev decides
  nothing in this study.

**The public check** uses topics of
[NTCIR-16 Data Search 2](https://research.nii.ac.jp/ntcir/workshop/OnlineProceedings16/pdf/ntcir/01-NTCIR16-OV-DATA-KatoM.pdf),
which people graded. It is the only part with grades from people, and it has three limits:

- The searches are for government statistics, not for this catalog.
- 554 of our 14,514 training pairs come from other topics of the same collection.
- Only the datasets that people graded for a topic are ranked, about 79 for each topic. So
  every result has a grade, but a model has to order a short list, not search a catalog. The
  values can't be compared with those of NTCIR.

The check has 8,252 grades of 6,838 datasets. Of the 130 topics, 26 have no relevant dataset and
don't count. The product's rules for records refuse 13 datasets, which had 14 grades.

### Each training

| Seed | r07, test | Lead over the base | r07, dev | C2 recipe, test | C2 recipe, dev |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 72.50 | +4.69 | 82.86 | 70.12 | 81.51 |
| 2 | 72.72 | +4.90 | 82.09 | 68.54 | 80.46 |
| 3 | 70.65 | +2.83 | 80.85 | 65.99 | 76.53 |

All three trainings of r07 are above the base on both sets. Seed 1 is the candidate for the
product. It had the median score on the validation set, and it was
[named](https://github.com/ThreeMonth03/depositarAI-research/issues/26#issuecomment-8131361794)
before the test set was opened.

### Each language and other metrics

These numbers describe the test set. No test was planned for them, so they have no interval.

| Test set, vectors | n | Base | r07 | Difference |
| --- | ---: | ---: | ---: | ---: |
| nDCG@10, Traditional Chinese | 199 | 63.91 | 68.20 | +4.29 |
| nDCG@10, English | 48 | 79.22 | 79.47 | +0.25 |
| nDCG@10, Japanese | 30 | 77.94 | 82.61 | +4.67 |
| nDCG@10, Chinese mixed with another language | 22 | 64.47 | 75.02 | +10.55 |
| MRR@10: one divided by the rank of the first relevant result | 299 | 69.60 | 72.82 | +3.22 |
| Success@10: the question's own dataset is in the first ten and has the highest grade | 300 | 79.00 | 80.22 | +1.22 |
| Recall at 20: share of the known relevant datasets in the first 20 | 299 | 82.00 | 85.97 | +3.97 |
| Recall at 20 after fusion | 299 | 80.84 | 83.52 | +2.68 |

- For 2 test questions and 3 validation questions, the dataset that they were written for didn't get
  the highest grade, so no system can succeed on them. On dev, there is no such question. Of the
  109 questions there, 91 have a target and count for success@10.
- The languages don't behave alike on every set. In stage 5 on the validation set, r07 is 5.03 points
  **below** the base in Japanese (n = 20) and 2.98 above it in English (n = 31). On the public
  check, it is 7.65 above it in English (n = 43). Small groups move a lot.
- On dev, 103 of the 109 questions count for nDCG@10: 89 Chinese, 9 English and 5 mixed.

## Where the gain comes from

These groups split the primary result. They are exploratory and have no p-value.

| Test questions | n | Lead of r07 over the base |
| --- | ---: | ---: |
| Written by Claude | 149 | +3.40 |
| Written by Codex | 150 | +4.88 |
| The target record has one chunk | 124 | −0.25 |
| The target record has several chunks | 175 | +7.25 |
| All, without the project with the most questions | 253 | +3.92 |
| All, but each project counts the same | 299 | +4.35 |

- The lead is there for the questions of both writers, and it stays without the largest project.
- It comes from records with several chunks. The study can't say why. 2,077 of the training pairs
  use a later part of a long record, and cutting the training documents hurt.

### After fusion with keyword search

| Test set, nDCG@10 | n | BM25 | Base | Base, fused | r07 | r07, fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All questions | 299 | 34.09 | 67.82 | 53.97 | 71.96 | 55.90 |
| Chinese and mixed, no important word of the title | 133 | 11.54 | 47.91 | 30.36 | 54.77 | 34.00 |
| Chinese and mixed, at least one | 88 | 76.76 | 88.23 | 88.79 | 90.20 | 88.98 |
| English and Japanese, not split | 78 | 24.41 | 78.73 | 54.93 | 80.68 | 55.91 |

The fusion costs r07 20.77 points for questions without a word of the title, 24.77 for the English
and Japanese ones, and 1.22 for those with such a word. So it hurts where BM25 finds little. With
equal weights, wrong results of BM25 can push right ones down. The authors had to avoid the words
of the title in half of the Chinese and mixed questions. Real users may do this less often, so the
fusion may look worse here than in use. It is also not the fusion of the product, which can weight
the two lists differently.

## The ablations

An ablation changes one thing in r07 and trains again with three seeds. All values are on the
validation set (n = 195 questions in 98 families). r07 has 73.58 there and the base 69.17.

| Change | Compared | nDCG@10 | Lead in points | p after Holm | Result |
| --- | --- | --- | ---: | ---: | --- |
| Data source | Our data against ready-made question sets, 8,038 pairs each | 73.65 against 68.12 | +5.53 [3.12, 8.09] | 0.0008 | Gain |
| Hard negatives | One for each query against none | 73.39 against 73.58 | −0.19 [−1.75, 1.36] | 0.8045 | No clear difference |
| People only | 4,831 pairs with a query from people against all 14,514 pairs | 74.59 against 73.58 | +1.01 [−0.98, 2.89] | 0.5967 | No clear difference |
| Length | Training documents cut at 192 tokens against 384 | 71.36 against 73.58 | −2.22 [−3.31, −1.14] | 0.0008 | Loss |

- **Data source.** The [ready-made set](phase-1-arm-r.md) has questions about Wikipedia and
  similar texts, in more languages. Both sides were cut to pairs with a usable hard negative, a rule
  from before the search. But r07 uses no hard negatives, so both sides trained without them. The
  result compares these two subsets, not two ways to choose hard negatives.
- **People only.** The higher score belongs to the side with fewer pairs, which also has fewer
  steps: 152 against 454. The study finds no sign that the 9,683 pairs with a title or tags help.
- **Length.** Only the training documents are cut. The search always encodes the whole chunk.
- The plan expected to find effects of about 2.5 to 4 points. That was an estimate, and the
  interval decides: the loss of 2.22 points is clear because its interval is narrow.
- After the fusion, the intervals of all four contain zero.

## How the recipe was chosen

Only the validation set chose. The 16 recipes were drawn at random before the first run, as a
[Latin hypercube](https://doi.org/10.1080/00401706.1979.10489755): each setting is spread
evenly over its range. Then followed a form of
[successive halving](https://arxiv.org/abs/1502.07943): many cheap trainings first, and few
expensive ones after that.

| Stage | Trainings | Result on the validation set (n = 195) |
| --- | --- | --- |
| 1 | 16 recipes and the C2 recipe on 5,000 pairs | r06 75.50, r05 75.50, r07 74.69 and r08 74.69 stay. The C2 recipe has 73.31, and the base 69.32 |
| 2 | These 4 and the C2 recipe on all 14,514 pairs | r07 73.59, r06 73.13, r08 73.05, r05 72.98, C2 recipe 71.55 |
| 3 | r07 and the C2 recipe with two more seeds each | r07 leads by 3.95 points [1.81, 6.18], so it becomes the final recipe |

Each score is the best of the epochs after which a training could stop.

**r07** has a learning rate of 2.5e-5, a temperature of 0.02, batches of 64, no hard negatives,
and stops after the second of three epochs. In training, queries are cut at 96 tokens and
documents at 384. The loss is [InfoNCE](https://arxiv.org/abs/1807.03748), which uses the other
documents of the batch as wrong answers. The optimizer is
[AdamW](https://arxiv.org/abs/1711.05101), and
[gradient caching](https://arxiv.org/abs/2101.06983) makes the batch fit on a small card.

- **Final grades** (exploratory). Each stage found new results, which were graded before it was
  scored. So the later stages knew more grades. With all grades of today, each stage would have
  kept the same recipes, and the lead of stage 3 is 3.79 [1.71, 5.95]. The margin in stage 1 is
  even smaller then: 0.01 points between the fourth and the fifth recipe.
- **A small set predicts the order only roughly.** Of the 10 pairs among the five recipes of
  stage 2, 7 have the same order as in stage 1, and 5 with the final grades.
- **Hours.** All 46 runs ended in their first attempt. None failed and none was stopped. They
  held one GTX 1080 Ti for 77.15 of the 110 planned hours. The training machine ran 13 of the
  fits of stage 1 by itself from a list, because the connection had broken once. The tables
  have the settings, steps and hours of each run, and these 13 fits.

## The questions and the grades

| Set | Questions | Families | Count for nDCG@10 | Use |
| --- | ---: | ---: | ---: | --- |
| Validation | 196 | 98 | 195 | Every choice |
| Dev | 109 | 32 | 103 in 31 families | Secondary. The first round was designed with it |
| Test | 300 | 150 | 299 | One run, encrypted until then |
| Public check | 104 | 104 | 104 | Secondary, graded by people |

- Two language models, Claude and Codex, each wrote half of the validation and test questions
  from real catalog records. They saw no search result. No family and no target dataset is in
  two sets.
- 16 of the 103 questions of dev are a later turn of a conversation ([C2-chunk
  report](embedding-c2-chunk.md)). The systems got them without the turns before. The validation
  set and the test set have no such question. Some other questions of dev were rewritten in the
  first round because keyword search had already solved them. So BM25 looks worse on dev than it
  is.
- One judge from each of the two models graded each new result as 0, 1 or 2 without seeing the
  system or the other grade. If they differed, there was a third judgment. A result on which
  the judges couldn't decide counts as zero.
- **The size of the test set** was chosen by a simulation. With 300 questions, the chance to
  find a true gain of 3 points is 48%, and for 5 points it is 84%.
- **Every result in every top ten had a grade or was marked as undecided before a score was
  made.** The scoring program refuses to work otherwise. Before each score, the keeper
  also compared the grades with the answers of the judges, 10,105 pairs of the test set and 1,771
  of dev, and found no difference.

| Pool of stage 4 | New pairs | Different first votes | Kappa | Undecided |
| --- | ---: | ---: | ---: | ---: |
| Dev | 1,771 | 67 | 0.458 | 66, of which 46 in later turns |
| Test | 10,105 | 505 | 0.878 | 316 |

- Cohen's kappa is the agreement of the first votes beyond chance: 1 is perfect, and 0 is chance.
  On dev, 1,698 of the 1,771 new pairs have grade 0.
- **Do the judges still grade as before?** Some pairs with an old grade were mixed into each
  pool. On dev, Claude gave the old grade again for 170 of 177 and Codex for 169. On the test
  set, it was 992 and 960 of 1,010. The middle grade is less stable: of the 43 pairs of the test
  pool with an old 1, Codex gave a 1 again for 21. No old grade was changed.
- One packet of pairs went to a new session of Claude, because the first answer didn't have the
  right pairs. That was the only repeated step of the last stage.
- **Undecided results** in the first ten of all test questions, by vectors: 138 for the base,
  139 for C1, 134 to 155 for the C2 recipe, 141 to 164 for r07, and 92 for BM25. So r07 has
  more of them than the base, and they count against it. The tables have the counts for every
  system, also after fusion.

**Openings.** By its journal, the only run on the test set started on 2026-12-28 at 13:37 UTC. It
was scored once. Before that, dev and the public check were scored once for the report and once
more in a rehearsal, in which the validation set took the place of the test set. The tables have
the time of each step.

**Dev in the product.** Product issue #698 uses the same dev questions to compare r07 and the base
in the whole search. When this report was written, that issue had no result yet. It has one now, and r07
wasn't adopted. Earlier, it had
results of the first round graded on dev. Its new grades for r07 stay out of the dev set of this
study.

## The training data

[B-v5](../embedding/bv5/DATA_CARD.md) has 14,514 pairs of a query and a document that answers
it, from ten public sources. In 4,831 pairs, people wrote the query. In the other 9,683, a
catalog record asks with its own title or tags. Of all pairs, 2,077 use a later part of a long
record, and at least 1,000 were wanted.

| Check of a random sample by two blind judges | Bad | Allowed | Votes | Kappa |
| --- | ---: | ---: | --- | ---: |
| 200 questions that a model wrote | **31, failed** | 11 | Claude 18, Codex 31, both 17 | 0.65 |
| 37 of them that passed stronger filters and weren't used to choose these | **4** (11%, 4% to 25%) | about 3% | | |
| 200 hard negatives, first version | 7 | 11 | Claude 8, Codex 7, both 7 | 0.93 |
| 200 hard negatives, final file | 6 | 11 | Claude 8, Codex 7, both 5 | 0.65 |

- **The plan failed here.** A language model was supposed to write whole questions for the
  catalog records. They weren't good enough, so none is in the set, and the records ask with
  their titles or tags. Such pairs are easy, because the title also stands in the document.
- **Overlap with the question sets.** Each row was compared with all question sets by character
  pieces and by title. 58 rows left the ready-made set, some of them drawn at random, so that nobody
  can tell which rows are close to a question. The comparison can't find a question that asks the
  same in other words.
- **Time.** Trying to write questions and choosing the hard negatives took about 15.4 hours of
  the card. The limit was 26.

## What we changed, and when

From the first score of a recipe of this round on, the primary test, the comparisons and their
groups for Holm's method stayed the same. The
[protocol](../docs/PROTOCOL.md#changes) has all changes with their reasons.

| Date | Change | What we had seen |
| --- | --- | --- |
| Dec 22 | Four questions left the validation set, because they repeated two test families | **Answers and scores** of BM25, the base, C1 and the C2-chunk model on this set. No recipe of this round |
| Dec 22 | Rules for undecided results and for grading after each stage | No score of this round |
| Dec 23 | The written questions failed their check. The filters changed once. The goal fell to 10,000 pairs with 1,000 later parts, and the limit for data work rose from 16 to 26 hours | **The failed check.** No score of this round |
| Dec 23 | The new filters missed the bar in their own test, so titles and tags replaced written questions without a second check. The bar had been agreed before the count, but not published. "People only" replaced another ablation | **This test.** The author of the filters had also read the bad questions of both halves before. No score of this round |
| Dec 24 | A second check of the hard negatives, because 330 of 14,523 rows had changed | **The first check,** which had passed. No score of this round |
| Dec 24 | New hours for each stage, 6.5 instead of 6 for the last one, and the queue for 13 trainings. The budget stayed at 110 | The speed of the pilot. No score of this round |
| Dec 26 | Rules for ties and for a restart. A second hash fixes the validation set | Losses, times and numbers of ungraded results of stage 1. No score of this round |
| Dec 26, 27 | The scores with the final grades and the groups of the gain came into the report. Exploratory | On Dec 27, **the scores of stage 1** |
| Dec 27 | A restart accepts judgments that were added later | **The scores and the choice of stage 1** |
| Dec 28 | Stricter checks around the test run. Rules for the judges' answers, for repairs, for time and crashes, for equal seeds, and for the words *gain* and *loss* | **The scores on the validation set.** None of this round on dev, the public check or the test set |
| Dec 28 | In this report: the examples of errors, the fall from 5,000 to all pairs, the C1 and C2 recipes against the base, the fusion for English and Japanese, and "no clear difference" for the protocol's "not measured". Exploratory | **The score on the test set** |

## Examples of errors

The keeper of the test questions read two random samples after the score: 12 of the 31 questions for
which no training of r07 has a relevant dataset in the first ten, and 5 of the 12 for which all
three trainings have one by vectors and none after the fusion. The samples illustrate possible
errors. They don't show how often each kind occurs.

| Nothing relevant in the first ten | Cases in the sample |
| --- | ---: |
| The catalog has many nearly identical project records. The model finds the right kind, but from another county, another batch or another phase | 5 |
| The question is Chinese and the record is English. Chinese records on a similar subject come first. In 2 of the 3 cases, the right one stands at rank 18 to 25 | 3 |
| The question names a place in another way than the record: a landmark, a neighbour or a wider region | 2 |
| The question asks for one detail among many in the record | 2 |

- One of the 12 has no score and isn't an error of the model. The base and all trainings of r07 have
  its target in first place, but the judges couldn't decide whether the record answers it.
- In 7 of the 12, at least one training of r07 doesn't have the target in its first 50 results,
  and in 3 of these none has it.
- **Lost by the fusion:** in all 5 cases of the sample, question and record share few or no words,
  and BM25 doesn't have the target in its first 50 results. In 2 of them, all three trainings of
  r07 had it in first place. The opposite, a relevant dataset that only the fusion finds, happens
  for 2 of the 300 questions.
- **Base and r07:** for 7 questions, all three trainings of r07 have a relevant dataset in the
  first ten and the base doesn't. For 2 questions, it is the other way round.

## What the study didn't test

- **Grades from people for this catalog.** The same two families of models wrote and graded the
  questions. Their agreement shows that the grades are consistent, not that they are right.
- **The product as a whole,** with its own fusion and its second sorting, its speed, and the size
  of the index.
- **Other catalogs,** conversations of several turns on the test set, and the larger encoder there.
- **More than three seeds.** The intervals speak about new questions, not about new trainings.
  The model has no dropout, so a seed only changes the order of the pairs and the choice of
  hard negatives.
- **Adapters such as LoRA,** which change only a small part of the weights.
- **Smaller languages.** Only Chinese, English and Japanese are measured. The training set also
  has Dutch.
- **What the base already knew.** It may have seen some of the public texts, also those of the
  public check.
- **All overlaps in meaning.** Only the 20 closest pairs of validation and test families were read.
  Another pair that asks the same may exist.

**Not reported,** although the protocol asks for it:

- **How the first two judges agreed in stages 1, 2, 3 and 5.** The votes lie in the closed archive
  of the keeper, which we don't open again.
  [#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26) has the agreement for the
  first pool of the validation set, and
  [#47](https://github.com/ThreeMonth03/depositarAI-research/pull/47) for that of the projection.
- **How often each judge couldn't decide,** and the share of equal votes without these pairs. Same
  reason.
- **How often each old grade came out again,** except for Codex and the grade 1 above. Same
  reason.
- **How many rows the overlap screen removed from B-v5.** The list has 99 IDs, but it also holds the
  records that the judges saw and random rows. It doesn't separate them, on purpose.

## How to repeat it

**What anybody can do.** The sources of the training data, the code and the settings are public.
The base model is, too.

1. Build the training set with the commands of the
   [data card](../embedding/bv5/DATA_CARD.md#rebuild-and-maintenance). `ours.jsonl` must have
   the SHA-256 `c2e5a91c717be253d041a08b8bd25c2f25e895ab6839b5ff6b9f7261f25bfa43`.
2. Train with the recipe file in the
   [model card](../embedding/bv5/MODEL_CARD.md#training-recipe-and-hyperparameters). On a GTX
   1080 Ti, seeds 2 and 3 took 1.45 and 1.43 hours. That includes the encoding of the catalog,
   which this command doesn't do.

   ```bash
   uv run --group train python -B -m embedding.train ours.jsonl BASE OUTPUT --config r07.toml
   ```

   `BASE` is the folder of the base model. `OUTPUT` is an empty folder outside of the checkout
   that only you can read (mode 700).
3. Make the public check, encode it and score it. The
   [README](../README.md#repeat-a-training-and-the-public-check) has the commands, and says what
   the 8-bit files need. These steps train seed 1. Its 8-bit file gets 51.35, and that of the base
   42.27. In full precision, they get 50.81 and 42.23. The 50.53 of r07 in the tables above is the
   mean of all three trainings, each in 8 bits.

**What nobody outside can do.** The validation, dev and test questions and their grades stay
private, because published questions could end up in training data. The weights of seed 1 are on
[Hugging Face](https://huggingface.co/threemonth03/Llama-depositarai-dataset-search-embeddinggemma-2).
Those of the other seeds aren't published, but the training gives them again. `embedding/final.toml` has
all SHA-256.

**Repeated twice.** On 2026-12-28, two AI agents that hadn't written the code repeated seed 1
from a fresh clone, as section 8 of the protocol asks. Both got the published bytes of the training
file, of the weights and of their 8-bit file. The public check gave 51.35 with the questions on the
CPU, as published, and 51.24 with the questions on the graphics card.

- Both used a GTX 1080 Ti, like the study. Nobody has tried another kind of card.
- The first agent had to read the code for the recipe file and for the 8-bit files. The second
  followed the README. One command in it failed, and some for the 8-bit files were missing. The
  README has them now.
- An own export of the base in 8 bits has another hash than the public file that the study used,
  and the same score.

**How the numbers here were made.** The keeper of the questions ran the programs of the
[last stage](../docs/FINAL.md) at commit `0fe358d`: `embedding.report` for the runs, scores,
openings and groups, `embedding.holm` for the p-values, and `embedding.title_words` for the two
groups of the fusion. Means over seeds, differences between two means without an interval, and
rounding were done for this report from the same files. Differences come from values that
weren't rounded, so some differ by 0.01 from the rounded numbers beside them.

## References

| Source | What this study takes from it |
| --- | --- |
| Schechter Vera et al., [EmbeddingGemma 2: Unified and Efficient Multimodal Representations](https://arxiv.org/abs/2610.37364) | The base model |
| van den Oord et al., [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) | The loss. Different here: documents that may be relevant don't count as wrong |
| Gao et al., [Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup](https://arxiv.org/abs/2101.06983) | Gradient caching |
| Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) | The optimizer |
| Bergstra and Bengio, [Random Search for Hyper-Parameter Optimization](https://www.jmlr.org/papers/v13/bergstra12a.html) | Random instead of grid search |
| McKay et al., [A Comparison of Three Methods for Selecting Values of Input Variables in the Analysis of Output from a Computer Code](https://doi.org/10.1080/00401706.1979.10489755) | Latin hypercube for the 16 recipes |
| Jamieson and Talwalkar, [Non-stochastic Best Arm Identification and Hyperparameter Optimization](https://arxiv.org/abs/1502.07943) | Successive halving. Different here: 4 of 16 stay, and the next trainings start anew |
| Karpukhin et al., [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906) | Hard negatives from BM25 |
| Qu et al., [RocketQA: An Optimized Training Approach to Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2010.08191) | A second model removes hard negatives that may be relevant |
| Wang et al., [Text Embeddings by Weakly-Supervised Contrastive Pre-training](https://arxiv.org/abs/2212.03533) | Ranges for temperature and learning rate |
| Burges et al., [Learning to Rank using Gradient Descent](https://doi.org/10.1145/1102351.1102363) | The gain in nDCG: the grades 0, 1 and 2 count as 0, 1 and 3 |
| Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019) | Keyword search |
| Cormack et al., [Reciprocal rank fusion outperforms Condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114) | The fusion |
| Efron and Tibshirani, [Bootstrap Methods for Standard Errors, Confidence Intervals, and Other Measures of Statistical Accuracy](https://doi.org/10.1214/ss/1177013815) | The intervals. Different here: whole families are drawn |
| Holm, [A Simple Sequentially Rejective Multiple Test Procedure](https://www.jstor.org/stable/4615733) | The correction for several tests |
| Kato et al., [Overview of the NTCIR-16 Data Search 2 Task](https://research.nii.ac.jp/ntcir/workshop/OnlineProceedings16/pdf/ntcir/01-NTCIR16-OV-DATA-KatoM.pdf) | Topics and grades of the public check |
| Babakhin et al., [Nemotron 3.5 Embed and Rerank: Open State-of-the-Art Models for Multimodal and Multilingual Retrieval](https://arxiv.org/abs/2612.02850) | The larger encoder |
| Microsoft, [model card of harrier-oss-v1-270m](https://huggingface.co/microsoft/harrier-oss-v1-270m) | The encoder of similar size. It has no paper |

In-house methods: ranking a dataset by its best chunk, the choice among 1,000 hypercubes, the
overlap screens, the projection, and the grading by two families of models.
