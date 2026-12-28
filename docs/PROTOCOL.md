# Protocol of the embedding study

This page is fixed before the first new training run. Before any new score is computed,
a second file, `embedding/round2.toml`, fixes what this page leaves open: the hashes of
the data and the question sets, the exact versions of all baselines, the 16 recipes, all
seeds, the settings of BM25 and the fusion, and the text of the grading guide.

A change made after a new score is known gets a date, a reason, and the label
"exploratory". Its result can't support a claim of section 6. A run that crashes is
repeated once with the same settings; if it crashes again, it counts as failed.

**Question.** Does fine-tuning a small multilingual encoder on public data improve
dataset search for this catalog? If so, which part of the recipe causes it?

The first round (#1, #19) can't answer this. Four independent reviews on 2026-12-22
found no error in the published dev scores, but they found that:

- the dev set both selected the checkpoints and reported the gain;
- only two recipes were tried, and the second one followed after the first missed its
  target;
- the ready-made data was never trained with the second recipe, so the gain can't be
  credited to our own data;
- in 65% of the training pairs, the query is copied word for word from the document;
- the gain in vector search mostly disappears in a first estimate that adds keyword
  search;
- nobody outside can rebuild the training set.

## 1. Sets

| Set | Content | What it may be used for |
| --- | --- | --- |
| Training | Public data, version B-v5 (section 2). Ready-made question sets, Arm R, as the control. | Fitting |
| Validation | 196 new questions in 98 families | Every choice: recipe, epoch, data mix |
| Dev | The questions of #499: 31 families | One comparison for each finalist. It supports the result but doesn't decide, because the first round was designed with it |
| Test | 300 new questions in 150 families, sealed | One run. It answers one primary question: the final recipe against the base. The comparisons with BM25, C1 and the C2-chunk recipe are secondary |
| Public check | The test topics of NTCIR-16 Data Search 2, graded by people outside this study | One run, before the test set is opened. It is secondary and never decides |
| Old held-out | The sealed part of #499 | Only the product decision in ThreeMonth03/depositarAI#698 |

A **family** is a group of questions with the same intent or the same target dataset.
Datasets with nearly the same title count as one target. Families are assigned to a set
before a question is written. No family and no target dataset is in two sets. Training
data is screened against all question sets, by text overlap and by title. The report
gives the number of removed rows. All questions are complete in themselves; none needs
an earlier message. A question isn't changed or removed after any system has answered
it. (In #499, some dev questions were rewritten because keyword search already solved
them. That makes keyword search look worse on dev than it is.)

**One exception.** On 2026-12-22, two families with four questions were removed from the
validation set, because they asked the same as a test family in other words. BM25, the
base, C1 and the C2-chunk model had already answered them. The test set stayed as it
was. A new session of a language model decided this from the questions alone, and no
score played a part. It read the 20 closest pairs of families, not all pairs, so another
such pair may still exist. No recipe of the second round had a score at that time. After
the first one has a score, the rule holds without an exception.

**Why these sizes.** In the first round, the scores of a fine-tuned model and the base
differed by a standard deviation of 24 points for each question, and two recipes by 7 to
13. A simulation with these values gives the chance that the test finds a true gain:

| True gain on nDCG@10 | 150 test questions | 300 test questions |
| --- | --- | --- |
| 3 points | 26% | 48% |
| 5 points | 59% | 84% |
| 7 points | 85% | 99% |

The validation set only has to rank recipes. With 200 instead of 300 questions, the
chosen recipe is about 0.1 points worse on average. It has 196 since version 2.

**Who writes the questions.** Two language models, Claude and Codex, each write half of
the new questions from real catalog records. They don't see any search result. The
languages follow the catalog and its users: about two thirds Traditional Chinese, the
rest English, Japanese and mixed. At least a third contain a condition on time, place or
format, and at least a third share no important word with the title of the target.

**What this means for the fusion.** The authors had to avoid the words of the title in
half of the Chinese and mixed questions. Real users may do this less often. BM25 fails
on such questions, so the fusion with equal weights looks worse here than it may be in
use. The report gives the fused result for both groups. For the unchanged base model on
the validation set, nDCG@10 is:

| Chinese and mixed questions | Scored | BM25 | Base | Fused |
| --- | --- | --- | --- | --- |
| No important word of the title | 76 | 8.2 | 48.8 | 28.3 |
| At least one | 67 | 83.2 | 90.3 | 90.7 |

`embedding.title_words` forms the groups. It compares pairs of Han characters and Latin
words of three or more letters. It ignores those in more than 3% of all titles, and a
short list of English words such as "the" and "data", which stands in
`embedding/title_words.py`.

**Who grades.** The top ten results of all compared systems, by vector search and after
fusion, are pooled and shuffled. They are graded before a score is shown. One Claude and
one Codex judge grade each pair (0, 1 or 2) without seeing the system or the other
grade. If they differ, there is a third judgment, and the grade that two of three give
counts. For 0, 1 and 2 it is 1. If one judge can't decide and the other two differ, the
lower grade counts. If two of three can't decide, the result stays undecided. The report
gives the agreement. **No person has graded the questions of this study, and every
report says so.** Agreement between two models shows that the grades are consistent, not
that they are right.

The judges use the [written guide](../embedding/judge-guide.zh-TW.md) of the first round
without a change. After each stage of the search, the new top-ten results are graded
together with some that already have a grade. The scores of the stage come after that.
A later stage only adds grades or undecided results. Both stay as they were when
the stage used them.
A judge can also say "can't decide". Section 3 has the rule for such results. If the
primary comparison without them has another direction, the first paragraph of the report
says so.

**How the judges work.** These rules hold for each pool of stage 4:

- A judge gets the guide and one packet, and uses nothing else: no tool, no web page and
  no other file. The guide is older than the packets. What it calls `blind_id` and `query`
  is `pair` and `question` in a packet. It shows no earlier turn, because the systems
  don't get one either.
- An answer counts if it has each pair of the packet once, with 0, 1, 2 or `null` for
  "can't decide". Otherwise, a new session of the same judge grades the whole packet. The
  first complete answer counts. Its grades are never a reason to ask again.
- The third judgment comes from a new session of Claude or Codex. Chance decides between
  them for each question. The session gets only the pairs with two different votes, in the
  form of a packet, and no vote. In the search, only pairs without a grade got a third
  judgment: 86 from `claude-opus-5-6` and 40 from `gpt-6.2-sol`.
- The pairs that already had a grade show whether the judges still grade as before. They
  also get a third judgment if the judges differ. The report says how often each old
  grade came out again. Whatever this shows, the old grade stays and the run goes on. All
  systems of a pool have the same judges, so a change of the judges favours none of them.
- `embedding.merge_votes` applies the rule for two and three votes. It is the program of
  the search without its private paths. It also gives the agreement: the share of equal
  first votes and Cohen's kappa, over the new pairs that both judges could decide. The
  others are counted for each judge.

**The public check** is the only part with grades from people. Three crowd workers
graded each English pair of NTCIR-16 and five each Japanese pair. Their agreement was
only moderate (0.44 and 0.47), and the searches are for government statistics, not for
this catalog. Only datasets with a grade are ranked, because the grades cover the
results of other systems. The training set contains none of these topics, no dataset
that the graders found relevant to them, and no dataset with nearly the same title. The base model may
have seen this collection before; we can't check that. `embedding.public_check` makes the
question set. nDCG needs a relevant dataset, and 26 of the 130 topics have none. The other
104 are the questions: 43 in English and 61 in Japanese. Each is a family of its own.
Nobody wrote it for one dataset, so success@10 isn't defined here. The catalog has the
6,851 graded datasets of these questions, with the text that our training set would give
them, and BM25 counts its words there. The product refuses 13 of them, which takes away 14
of 8,266 grades and 2 of 1,470 relevant ones. The program names each of them.

## 2. Training data

- One command downloads or reads pinned snapshots, builds the set, and prints its hash.
  A second machine gets the same hash.
- Each source has a licence, a version, a count, a language and a sampling rule. Samples
  are random, with a limit for each publisher and each family of similar titles. "The
  first 6,000 results" isn't a sample.
- Column names of tables don't count as tags.
- The set covers every language with at least five records of real text in the catalog,
  if a source with a clear licence exists. The question sets only measure Chinese,
  English and Japanese, and the report says so.
- No text contains the name of a contact person, an e-mail address or a phone number.
- Most queries for catalog records are whole sentences. A local open-weight model writes
  them from the record and may not copy the title. Before they are used, two blind
  judges check 200 random pairs. The set is used only if at most 11 are bad (5.5%): then
  the upper end of the 95% interval (Wilson) is below 10%.
- **Fixed before the judges see a question,** in a public comment in #26: the commit of
  the filters, the writing model with its hash, the seed of the draw, and the hashes of
  the instruction, the thresholds, the judges' rubric and the file from which the sample
  is drawn.
- **The sample** is drawn with a fixed seed from the written questions alone, after all
  filters. Questions that people wrote aren't in it, because they would hide errors of
  the model. It has no record that a judge saw before.
- **How the judges count.** One judge is a Claude agent, the other a Codex run. Neither
  sees the other's verdicts or the values of the filters. A pair is bad if both say so,
  and good if both say so. If they disagree, a third judge decides: a new Codex run,
  because Codex was the stricter judge in the trial. It gets the disputed pairs mixed
  with as many undisputed ones, and isn't told which are which. A pair without a verdict
  is bad. The report gives the result, the count of each judge, their agreement and
  Cohen's kappa. The check of the hard negatives uses the same rule and the same limit.
- **If the check fails,** no pair is repaired or removed by hand. A rule may change
  once, for all questions, and a new sample is drawn. The report gives both results.
  After a second failure, no written question is used, and the fallback applies. It also
  applies if the revision misses the bar of its own test before the second check.
- **If the check of the hard negatives fails,** the limit for their score may change once,
  from 8 to 12 points below the right document. After a second failure, all recipes and
  both sides of the comparison with Arm R train without hard negatives, and the ablation
  "Hard negatives" is left out.
- **If the file changes after a passed check of the hard negatives,** by more than 1% of
  its rows, a new sample is checked. Then only the new result decides: if it fails, that
  is a failed check, and the rule above applies. The report gives all results.
- **The screens** against all question sets run last, on Arm R and on the finished file:
  after the last change of a query or a hard negative, also in the fallback. A row that
  they find is removed and not replaced. All sizes of our set count after them.
- **Later parts.** At least 1,000 queries should belong to a later part of a long record:
  any part after the first one, as the product splits it. If there are fewer, the report
  says so.
- **If the second check passes** and at least 8,000 pairs remain, the study goes on with
  them. With fewer than 8,000, the fallback applies. The number counts the whole set,
  with the pairs from people.
- **The fallback** was fixed before the second check. It applies since 2026-12-23,
  because the revision missed its bar. The set is the pairs from people and the catalog
  records with their own titles or keywords as queries. The ablation "Query style"
  already planned such queries. No model writes them, but they aren't whole sentences.
  The sources, quotas, screens and limits for the size stay the same. The hard negatives
  are chosen again for these queries, with the same rule and the same check. The report
  names the weakness of such a pair: the title also stands in its own document, so the
  pair is easy. It also gives the first check and the test of the revision with their
  numbers and intervals. The first check found 31 of 200 bad, with a 95% interval from
  11% to 21%.
- **Verdicts never select, drop or change a single pair.** Those of the trial and the
  pilot set four rules: the choice of the writer, the limit of the automatic check, the
  rule against copied titles, and the decision not to let the model write questions in
  another language than the record. The 180 records that were judged there are left out.
- Hard negatives have the language of the right document. A pair that may in truth be
  relevant is dropped, and the error rate is measured on a new blind sample.
- Queries and documents go through the same text functions as in the product.
- Each document names its family. In training, no document counts as a negative if it may
  be relevant, or if it has the family or the text of such a document, whatever its title
  is. So the model doesn't learn to tell two years of one statistic apart.
- The data card follows *Datasheets for Datasets*.

## 3. Metrics

- **Primary:** nDCG@10 of vector search. Each dataset scores as its best chunk. The grades
  0, 1 and 2 count as 0, 1 and 3 (Burges et al.). `trec_eval` counts the grades
  themselves, so numbers from it can't be compared with ours.
- **Always next to it:** the same after equal-weight fusion with BM25, recall of known
  relevant datasets at 20 after fusion (the reranker sees 20 candidates), MRR@10,
  success@10, and the primary metric for each language with its number of questions.
- **MRR@10** is the mean of one divided by the rank of the first relevant result, one
  with grade 1 or 2. It is zero for a question where the first ten results have none.
- A question for which no dataset at all is relevant has no nDCG, no MRR and no recall.
  The means and the comparisons leave it out. The report gives the number of questions
  behind each mean.
- **success@10** is the share of questions with a hit in the first ten results. A hit is
  a dataset that the question was written for and that has grade 2. All questions
  written for a dataset count. The report also gives the number of questions whose
  dataset didn't get grade 2, because no system can succeed there.
- One scoring program serves all sets. It makes no score while a top-ten result has no
  grade, also not during the search. An output that allows such results is marked
  "descriptive" and can't support a claim.
- A result on which the judges can't decide counts as zero, and the report gives the
  number, for vector search and for the fusion. The primary comparison is repeated
  without these results. A lower result with a grade can take their place, but no ungraded
  one. A grade for a dataset outside of the catalog stops the program.
- All systems rank all datasets. BM25 puts those without a match last, by ID. The fusion
  reads the first 50 results of each system, and from BM25 only real matches.
- `embedding/round2.toml` says which questions belong to which set. It knows them by a
  hash of their IDs and texts. A result for any other questions is descriptive. For the
  validation set, `embedding/inputs.py` has a second hash. It also covers the families,
  languages and targets. Both the search and the scoring program check it. For the other
  sets, `embedding/final.toml` has the hash of the whole file.
- **Restart:** before scoring a stage, the search saves private copies of its grades
  and undecided results beside the score. On restart it checks their hashes and those
  of the scoring code, settings, questions, catalog, metadata and rankings. It stops
  if an input is missing or changed, or if a judgment in the copies is missing or
  different in the current files. New judgments leave the saved score and choice in
  place. For an old score without copies, restart with the original files before
  adding judgments. The search makes the copies only if both hashes match.
- **Ties:** we use a tolerance of 1e-15. Two means tie if their difference is smaller
  than this. A gain or an end of an interval this close to zero counts as zero. This
  also applies to the samples used for the p-value. We add with `math.fsum` and keep
  the full means. The limit is above rounding noise near 1 and below 2.5e-13 / 196.
  Smaller leads can still tie when gains and losses nearly cancel.
- At each stage we take the first recipe tied with the best score. We use the recipe
  order in `embedding/round2.toml`. For a tie between epochs we take the earlier one.
- **Other ties.** The median seed of section 6 is the first one in the order of
  `fit_seeds` whose mean ties with the median. The projection follows the rule above,
  with the smaller learning rate first and then the earlier epoch. If two projects have
  the same number of questions, the one that comes first in the question file is the
  largest. Datasets without a project count as one project.
- **Threads:** Only the search and the final run fix the number of threads. The jobs of
  the search on the training machine set it to two, and `embedding.finals run` sets it to
  one. Local scoring inherits the thread settings of the caller.
  Changing this number can swap two close results. In stage 1 this happened in 1 of
  20,580 rankings and in no top ten.
- The test set is scored once, as described below.
- All arms of a comparison use the same number format: full precision during the search,
  the served 8-bit format for the finalists.
- **Intervals:** 95%, from 10,000 bootstrap samples of whole families. All arms and
  seeds score the same families, so each sample draws the same families for all of them.
  The scores of the seeds are averaged, and each seed is also shown.
- **How a sample is drawn.** Python's `random.Random` starts with the seed 499 for each
  comparison. The questions are sorted by their keys, and the families stand in the order
  of their first question. A family without a question that both sides can score isn't
  among them. A sample draws as many families as there are, with replacement. Its value is
  the mean over all of its questions, so a family with more questions weighs more. Of the
  10,000 sorted values, the 251st and the 9,750th are the ends of the interval.
- **p-values:** two-sided, from the same samples. k is the number of samples at or below
  zero, or at or above zero, whichever is smaller. Then p = 2 (k + 1) / 10,001, and at
  most 1. The fits don't vary in the samples, so intervals and p-values speak about new
  questions, not about new fits. If no question can be compared, there is no p-value.
  Such a comparison counts as p = 1 in Holm's method, and the report calls it "not
  measured".

**The test run.** The test set is encrypted. Only the keeper of the questions can open
it: an agent that builds no training data and no model. Nobody else starts this run. All
agents work under one account, so file permissions don't separate them. The checks below
prevent mistakes. Against somebody who changes the journals or takes the questions, only
the keeper and the encryption help. [The last stage, step by step](FINAL.md) has all
commands, who starts them and what stops them.

1. `embedding.finals build` prints `embedding/final.toml`, and it is committed. It names
   every model with its recipe, seed, checkpoint, tokenizer and prompts, and has the
   hash of every question file, of the settings and of the scores that chose the recipe.
   It also lists all result files of the report with their question set, and all
   comparisons with their group for Holm's method.
2. The dev set and the public check are scored. `embedding.finals run` is the command
   for every set. The first call writes the rankings and stops, and a later one scores
   them. In between, the two dev rankings get one pool, so that no dev score is made
   before the grades for both exist. The keeper names the files behind new grades: the
   list of the pairs and all answers of the judges. The dev set (`dev.json` with the
   questions, `dev.qrels` and `dev.undecidable.json` with the grades) moves to a
   permanent private folder. The hash of its questions stays the registered one.
3. The keeper does a full rehearsal in another clone. In its `embedding/round2.toml`,
   the validation set has the name "test". Its `embedding/final.toml` has the hashes of
   this file and of the validation questions. All else stays: the commands, the models
   and the comparisons. Dev and the public check are scored there again, because a
   result belongs to one `final.toml`. The rehearsal reads a copy of the validation set,
   and pairs without a grade are graded in that copy. Each try has a new output folder,
   with a copy of `stage-5.json` if `final.toml` lists it, and a new home folder
   (`HOME`) for the journals. So it can be repeated after a fix. The scoring,
   `embedding.title_words`, `embedding.holm` and the table of the test gain must finish.
   Nothing is decrypted for the rehearsal. Its rankings also show whether the validation
   set has enough graded pairs for the pool of the test set.
   The journals of all tries are kept, because the report lists each run on dev.
4. The keeper makes a private folder for the test run and copies all other results that
   `final.toml` lists into it. The program looks for them next to `test.json`. Then the
   keeper decrypts the test set and starts the run. The program goes on only if
   `final.toml` is committed, all of these results exist, and the journals in this home
   folder have their scores. Before it encodes a question, it writes the time, the commit
   and the hashes of `final.toml` and of the scoring code into the journal. From then on,
   it accepts no other `final.toml`, no other scoring code and no other place for the
   result. It writes the rankings and their hash, and stops.
5. From the rankings, `embedding.pool` builds the pool for the judges: the top ten of
   all systems and, as in the validation set, the dataset that each question was written
   for. Each pair is there once. For ten new pairs, there is one of the validation set
   that already has a grade, because the test set has none. The order is random. The
   judges don't see the system, the rank or an older grade. The keeper adds the new
   grades to the grade file. The result will have the hashes of that file and of the
   rankings.
6. The same command now scores the test set, once. Before it computes a metric, it stops if
   a top-ten result or the dataset of a question has no grade, if a grade isn't the one
   that its votes give, or if the rankings aren't the graded ones, byte for byte. Then the
   journal gets the hashes of the rankings, of both files with grades and of the files
   behind them. After the score, it gets the hash of the result, and only then the result
   gets its place. A repeated command only prints it, and only if the grades are still the
   same. The programs for the report also accept only results with a hash in the journals.
   The result has only means, intervals and counts, so it is kept next to the other
   results. Before anything is deleted, `embedding.title_words` computes the fused
   result for the two groups of section 1, from the questions, the rankings and the
   grades. It stops if its means for all questions aren't those of `test.json`. The
   rankings and the grades are then kept encrypted. The keeper deletes the plain copy,
   the folder of the run and the folder of the grading, but only after all tables of
   section 7 exist. The last two have the questions, too.

**The journals.** There is one place for them: the folder `.depositarai-research-journals`
in the home folder of the account. Only the keeper copies them, and nobody edits them.
Another home folder is only for a rehearsal. If a power cut leaves half a line at the end,
the keeper saves a copy of the file, removes this half line, and the report says so. The
program then does the step again, or stops as described below.

**After a crash,** the same command goes on. The program compares all files with
`final.toml` before it encodes a question, and the vectors again before it scores. Each
result has the hash of its `final.toml`, and `embedding.holm` accepts no other. A start of
`embedding.finals run` isn't a fit: it can be repeated until the score begins. The report
lists each start.

**Two cases need a decision** of the coordinator and a row under "Changes". Then the option
`--repaired` lets the run go on, and the journal says so:

- The program itself had to be repaired. The scoring code and `final.toml` stay as they
  are, and the rankings must come out as before if they were already written.
- A run ended after the journal had the files for the score, but before it had the hash of
  a result. Nobody can tell from the journal whether somebody saw a score. The program
  accepts only the same files. If the first try left a score in the folder of the run, it
  takes this one. If not, it scores the files again. A temporary file isn't a score.

If there is no way to a score under these rules, the report says that the test gave no
result.

## 4. Baselines

BM25; the unchanged base model; C1; the C2-chunk recipe on the new data; one more
off-the-shelf encoder of similar size and one larger one; and a linear projection
trained on the frozen vectors of the base. The last one shows how much a very cheap
method gets.

**Two number formats.** The base, C1, the C2-chunk recipe and the final recipe are
compared in the 8-bit format of the product, on dev and on the test set. The two other
encoders and the projection have no such format. They are compared with the final recipe
in full precision, and only on dev. The final recipe was chosen on the validation set,
so that set would favour it. Dev was already used in the first round, so these numbers
are secondary.

**The projection** is one matrix for questions and documents. It starts as the identity
and is trained for 10 epochs with the loss, temperature, negatives, batch and text
limits of the final recipe. As for the recipes, the validation score chooses the
learning rate (1e-4, 1e-3 or 1e-2) and the epoch after which it stops.
`embedding/round2.toml` has the rest.

**The 8-bit files** can be rebuilt. `embedding/round2.toml` names the version of the
converter, the format, the tokenizer and the name inside of the file.
`embedding/final.toml` names the checkpoint of each file. The same checkpoint then gives
the same file, byte for byte. The files of the base and of C1 come from the first round.
A new export of the base has the same 413 tensors. Only names and the chat template in
its header differ.

## 5. Hyperparameters

| Setting | Values | Reason |
| --- | --- | --- |
| Learning rate | 5e-6 to 1e-4, log-uniform | E5 was fine-tuned with 3e-5, 2e-5 and 1e-5 for its small, base and large model. The range goes further on both sides |
| Temperature | 0.01, 0.02, 0.03, 0.05 | E5 uses 0.01; the first round used 0.05 |
| Hard negatives for each query | 0, 1, 2 | DPR: one helps much, a second hardly |
| Effective batch | 64, 128 | More negatives; gradient caching keeps the memory constant. With 5,000 pairs, a batch of 256 leaves 20 steps for each epoch, so stage 1 would test the number of steps instead |
| Stopping point | After epoch 1, 2 or 3 | Checkpoints of one fit. The learning rate always falls to zero over three epochs, so stopping after epoch 1 isn't the same as a one-epoch fit |

Fixed: 384 tokens, AdamW with weight decay 0.01, 5% warm-up, all layers, the prompts of
the product.

**Search:** random search with successive halving. One recorded seed draws the 16
recipes before the first run. They form a Latin hypercube: each setting is spread evenly
over its range. In 16 random recipes, two settings can still move together by chance, for
example a large batch and a low learning rate. So the seed draws 1,000 sets, and the one
with the smallest correlation between settings is used.

The **C2-chunk recipe** has learning rate 2e-5, temperature 0.05, batch 64 and no hard
negatives, because 95% of its pairs had none in the first round. Two things differ from
the first round: the learning rate falls over three epochs instead of two, as for all
recipes, and queries are cut at 96 tokens instead of 48. The old limit cut 2.8% of the
training queries.

| Stage | Runs | Data | Hours |
| --- | --- | --- | --- |
| 1 | 16 random recipes and the C2-chunk recipe | A random 5,000 pairs, in which each source and language keeps its share | 31 |
| 2 | The best 4 and the C2-chunk recipe | All pairs | 18 |
| 3 | The best 1 and the C2-chunk recipe, two more seeds each, up to the chosen epoch | All pairs | 7 |
| 4 | Dev and test runs, baselines | | 6.5 |
| 5 | Four ablations, three seeds each, in the order below | See below | 22 |

The hours come from the pilot on the real training data (2026-12-24): 2.15 minutes for
1,000 documents, and 16 minutes for encoding the catalog with one checkpoint, which is
included. They are for 14,514 training pairs, one hard negative on average, and a stop
after epoch 2. The total is about 85 hours, with the pilot. With two hard negatives in
the final recipe it is about 98 hours, which still fits. With two and a stop after
epoch 3, it would be about 113 hours. Then the last ablation is left out, as described
below. The hours of stage 4 come from the speed of a sample of the catalog in 8 bits.

**Budget: 110 hours** on one GTX 1080 Ti. A short pilot measures the real speed on the
new data before stage 1. It computes no score. The training set has 8,000 to 15,000
pairs, so that the plan fits. If a smaller set needs fewer hours, they buy no more
recipes and no more seeds. If time runs out, the last ablations are left out, and the
report says so. An ablation without all its seeds isn't scored. Stages 1 to 4 are never
shortened: stage 1 starts only if the dearest case of stages 1 to 3 fits. The ablations
run before stage 4, so that every planned comparison is known before the test set is
opened.

**One rule for time and crashes.** 6.5 of the 110 hours stay free for stage 4. A fit of
another stage starts only if its expected time fits into the rest, also when it repeats
a crashed one. Stage 4 always runs to its end, even beyond its 6.5 hours, because
without it no comparison has a result. In every stage, a job or fit that crashes is
repeated once, and never a second time.

Writing the questions and choosing the hard negatives isn't part of this budget. It has
its own limit: 26 hours in which its jobs hold the card, from the first trial of the
writers on 2026-12-22, with all checks and the fallback. Two of them stay free for the
fallback. If the others are used up before the second check has passed, the fallback
applies. The report gives the real time.

**Queue.** A lost connection must not leave the card idle. So the training machine can run
a list of fits by itself, one after another (`embedding.fit_queue`). A list has only fits
of one stage, in their registered order, and none that depends on a score still to come.
It is committed before the first fit that the queue starts. From then on, only the queue
can start these fits, and the search program only collects them. Before each fit, the
machine compares code, data, base model and settings with their digests, and the time
that the fit needs with what is left of the budget. One failed fit doesn't stop the
queue, but two in a row do. The search writes the row of such a fit in the table of runs
when it comes to it, which is after the start. The report names these fits and gives
their real times.

The **ablations** change one thing in the final recipe. They compare three seeds with
three seeds on the validation set. The seeds and the stopping epoch are those of the final
recipe:

1. **Data source and mining:** Arm R against our data, with the same number of pairs. A
   pair counts only if it has a hard negative that the loss doesn't mask. Arm R has 8,038
   such pairs of 8,936. `embedding.search subset` cuts both sides to the smaller number,
   with the registered seed. Both use one hard negative, or none if the final recipe has
   none. The two sides got their negatives in different ways, so this compares data and
   mining together. It needs six fits.
2. **Hard negatives:** none. If the final recipe has none, then one.
3. **People only:** only the pairs from people, without the catalog records. It shows
   whether the records help. It can't tell their content from the larger amount of data.
   In the fallback of section 2, it takes the place of "Query style", which compared
   written questions with titles and keywords.
4. **Length:** 192 tokens.

An exploratory ablation with the written questions that pass the revised filters is left
out, because the dearest case would then need up to 126 hours.

They can find effects of about 2.5 to 4 points. A smaller difference is reported as "not
measured", not as "no effect". The model has no dropout, so a seed changes the order of
the pairs and the choice of negatives. The report calls it that.

## 6. Decision

1. The **best new recipe** is the one with the best validation score after stage 2. The
   C2-chunk recipe doesn't count here. In stage 3, both get three seeds. The best new
   recipe becomes the final recipe if the interval of its lead over the C2-chunk recipe
   is above zero. If not, the C2-chunk recipe stays and is the final one. It also stays
   if no question can be scored. In that case we take its first epoch and first seed.
2. **"Fine-tuning improves vector search on new questions that language models wrote
   from catalog records and graded"** is the full sentence that the study can support.
   It needs an interval above zero for the final recipe against the base **on the test
   set**. This is the only primary test. The test scores all three seeds in one run,
   because the claim is about the recipe and not about one lucky fit.
3. All other comparisons are secondary, on every set. Holm's method corrects them in two
   groups: comparisons with the base and other baselines, and ablations. If dev and test
   disagree, the report says so, and the test counts. The comparison in stage 3 only
   chooses the recipe. It supports no claim, so it is in neither group.
4. **"Fine-tuning improves the product"** needs the end-to-end comparison in
   ThreeMonth03/depositarAI#698. Vector scores never support this sentence. The product
   candidate is the seed of the final recipe with the median validation score in stage
   3. `embedding/final.toml` names it before the test set is opened.

   That comparison may start after stage 3, before the ablations. The candidate is
   published first, with its seed and the hash of its 8-bit file. The result stays closed
   until `embedding/final.toml` is committed, which also lists the ablations that ran. It
   changes nothing in this study. Its use of the dev questions stands in the report, and
   its new grades stay out of the dev set of this study.

5. **How the report words a secondary comparison.** Its interval always stands next to it.
   It is called a gain or a loss only if its p-value after Holm's method is below 0.05.
   Otherwise it is "not measured", also if its interval alone lies above zero, and never
   "no effect". Two results disagree if one is above zero and the other below, whatever
   their p-values are. If no question of the primary test can be compared, the sentence
   of point 2 isn't supported.

**How often these rules are wrong.** The simulation assumes 70% agreement between the
ranking with 5,000 pairs and with all pairs. We don't know the real value; stage 2 shows
it for five recipes.

| If in truth ... | then ... |
| --- | --- |
| all recipes are equally good | the search replaces the C2-chunk recipe in about 6% of studies |
| recipes differ by 1 point (standard deviation) | the best new recipe is truly better in 95%, and replaces the C2-chunk recipe in 37% |
| recipes differ by 2 points | the best new recipe is truly better in 98%, and replaces it in 78% |
| fine-tuning doesn't help | the primary test claims a gain in about 3% |

## 7. The report always contains

- every run, also failed and stopped ones, with its settings and scores;
- each seed, all ablations and all baselines;
- the steps of each run, because fewer pairs also shorten the schedule, and the number of
  hard negatives that it really used;
- the number of ungraded and undecided results for each system, in vector search and
  after fusion, with BM25 on its own, and each run on dev and test from the journals;
- the use of dev in ThreeMonth03/depositarAI#698;
- the validation scores of stages 1 to 3 once more with the final grades, and whether they
  would have chosen another recipe. The choice itself stays;
- where the gain of the final recipe over the base on the test set comes from, without a
  p-value: the questions of each of the two writers; targets with one chunk and with
  several; all targets except those of the project with the most questions; and the mean
  in which each project counts the same;
- what the study didn't test: grades from people for this catalog, search in other
  collections, adapters such as LoRA, and more than three seeds;
- examples of errors, described without quoting questions;
- if nothing improves: the upper end of the interval, as "a gain above X points is
  unlikely with this data and budget".

The keeper makes the tables with one command, before the plain files are deleted:

```bash
python -m embedding.report LAB --finals RESULTS --set JOB.toml \
  --writers WRITERS.json --journal JOURNAL
```

| | What it is |
|---|---|
| `LAB` | The folder of the search |
| `RESULTS` | The scores and rankings of the final models |
| `JOB.toml` | The settings of the test run, with its `[set]`. Add the `[set]` of the validation run under the name `[validation]`, with the current files of grades and undecided results. |
| `WRITERS.json` | For each question key, whether Claude or Codex wrote it |
| `JOURNAL` | The record of each opening of a set. Give `--journal` once for each file, also for the rehearsals. |

For stages 1 to 3, `embedding.rescore final` scores the same arms and comparisons again,
with all the grades of the validation set. Each new score stands in `LAB` beside the old
one as `stage-N-final.json`. The report program checks the
hashes against `[validation]` and shows what each stage would have chosen from the runs
it made. The old scores and choices stay as they are. The program also reads the
projection scores that `final.toml` names in `[search]` from `LAB`.

For the gain without the largest project, all test questions count when finding the
project. Only questions with a score enter the mean. Even a group of one gets a row.

The report is complete when no line says "not available". The programs of this section
only read the score. So they may still be repaired after it, with a row under "Changes".

The authors add the figures for the checks of the training data, the screens, the time
spent on the data, the judges' first votes, their agreement and the checks of the grades.
From the scores they add MRR@10, success@10, the number of questions without a target
of grade 2, and nDCG@10 by language, with the counts behind each mean. They give the
coverage of the grades on the public set, the fused results of section 1 from
`embedding.title_words` and the p-values with the corrections from `embedding.holm`.

## 8. Rebuild

A lock file records the training environment. CI tests the loss, gradient caching,
pooling, truncation and ranking on the CPU. An agent that didn't write the code rebuilds
the data and one fit from the README alone, and its result lies within the spread of the
seeds.

## References

| Paper | What this protocol takes from it |
| --- | --- |
| Bergstra and Bengio, [Random Search for Hyper-Parameter Optimization](https://www.jmlr.org/papers/v13/bergstra12a.html) | Random instead of grid search |
| McKay et al., [A Comparison of Three Methods for Selecting Values of Input Variables in the Analysis of Output from a Computer Code](https://doi.org/10.1080/00401706.1979.10489755) | Latin hypercube for the 16 recipes |
| Jamieson and Talwalkar, [Non-stochastic Best Arm Identification and Hyperparameter Optimization](https://arxiv.org/abs/1502.07943) | Successive halving. We keep the best 4 of 16 instead of half, and start the next fits anew on more data |
| Karpukhin et al., [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906) | Range for hard negatives and batch size |
| Wang et al., [Text Embeddings by Weakly-Supervised Contrastive Pre-training](https://arxiv.org/abs/2212.03533) | Range for temperature and learning rate (E5) |
| Gao et al., [Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup](https://arxiv.org/abs/2101.06983) | Gradient caching |
| van den Oord et al., [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) | The loss |
| Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) | The optimizer |
| Holm, [A Simple Sequentially Rejective Multiple Test Procedure](https://www.jstor.org/stable/4615733) | Correction for several tests |
| Efron and Tibshirani, [Bootstrap Methods for Standard Errors, Confidence Intervals, and Other Measures of Statistical Accuracy](https://doi.org/10.1214/ss/1177013815) | Intervals; here whole families are resampled |
| Cormack et al., [Reciprocal rank fusion outperforms Condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114) | Fusion with BM25 |
| Kato et al., [Overview of the NTCIR-16 Data Search 2 Task](https://research.nii.ac.jp/ntcir/workshop/OnlineProceedings16/pdf/ntcir/01-NTCIR16-OV-DATA-KatoM.pdf) | The topics and grades of the public check |
| Kato et al., [A Test Collection for Ad-hoc Dataset Retrieval](https://doi.org/10.1145/3404835.3463261) | The collection of the round before (NTCIR-15), and how its grades were made |
| Burges et al., [Learning to Rank using Gradient Descent](https://doi.org/10.1145/1102351.1102363) | The gain 2^grade − 1 in nDCG |
| Schechter Vera et al., [EmbeddingGemma 2: Unified and Efficient Multimodal Representations](https://arxiv.org/abs/2610.37364) | The base model |
| Babakhin et al., [Nemotron 3.5 Embed and Rerank: Open State-of-the-Art Models for Multimodal and Multilingual Retrieval](https://arxiv.org/abs/2612.02850) | The larger encoder in the comparison |
| Microsoft, [model card of harrier-oss-v1-270m](https://huggingface.co/microsoft/harrier-oss-v1-270m), without a paper | The encoder of similar size in the comparison |
| Bonifacio et al., [InPars: Data Augmentation for Information Retrieval using Large Language Models](https://arxiv.org/abs/2202.05144) | Training questions written by a language model |
| Dai et al., [Promptagator: Few-shot Dense Retrieval From 8 Examples](https://arxiv.org/abs/2209.11755) | The same |
| Qu et al., [RocketQA: An Optimized Training Approach to Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2010.08191) | A reranker removes hard negatives that may be relevant |
| Gebru et al., [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) | The data card |
| Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) | The model card |

In-house method: keeping the least correlated of 1,000 hypercubes, ranking a dataset by
its best chunk, the overlap screens, and the grading by two model families.

## Changes

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-22 | The public check, the rule for languages, the rule for personal data and the separate limit for data work were added. | The plan for the training data showed that they were missing. No new score existed yet. |
| 2026-12-22 | MRR@10 and success@10 were defined in section 3. | They were only named. No new score existed. |
| 2026-12-22 | Results without a grade stop every score, not only the final one. Rules were added for undecided results, for BM25 without a match, for copies among the negatives, for the registered files, and for the test run and its steps. | A review of the scoring program showed that they were open. No new score existed. |
| 2026-12-22 | Four questions were removed from the validation set (section 1). The report gives the fused result for questions with and without a word of the title. | They repeated two test families. The first grades showed how much the fusion depends on the way the questions were written. BM25, the base, C1 and the C2-chunk model had scores on this set; no recipe of the second round had one. |
| 2026-12-22 | The 16 recipes are drawn as a Latin hypercube. The C2-chunk recipe, the query limit and the cuts of the training data are written down. | A first plain draw tied the batch size to the learning rate. The other points were open. No new score existed yet. |
| 2026-12-22 | The results of each stage are graded before the stage is scored, with the written guide of the first round. | Without a grade, a recipe that finds new relevant datasets would lose points in the search. No new score existed yet. |
| 2026-12-22 | The check of the written questions got rules for the sample, for judges who disagree, and for a failure. | They were open. The questions of the full set weren't written yet, and no new score existed. |
| 2026-12-22 | The model writes questions only in the language of the record. Questions in another language come from people: MKQA, and the names of Wikipedia articles in two languages. | In the trial and the pilot, both judges found 7 of 27 accepted questions in another language bad, but 2 of 84 in the same language. |
| 2026-12-22 | Hard negatives have the language of the right document, not of the query. | For questions about a document in another language, the old rule would teach the model to avoid documents in the language of the question. For all other pairs, both rules are the same. |
| 2026-12-23 | The baselines in full precision are scored on dev only. The settings of the projection and of the 8-bit export are written down. | They were open. No score of the second round existed yet. |
| 2026-12-23 | The first look at the test set fixes `final.toml`, not only the score. The grades aren't in that file any more. The rules for questions without a relevant dataset, for p-values, for the rehearsal and for the pool are written down. | A review of the program for stage 4 showed that the rankings could still have changed the plan, and that these rules were open. No score of the second round existed yet. |
| 2026-12-23 | The steps of the test run say where the results, the journals and the grades are, what the pool has, and what is kept (section 3). Section 1 says how a third judgment settles a difference, and which words of a title don't count. | The keeper read the text before the first rehearsal and found these points open. No score of the second round existed yet. |
| 2026-12-23 | More records were drawn from DataCite and Data.gov: at most 1,300 and 80 for each publisher, before 950 and 60. All records drawn before stay. | Fewer queries than expected passed the filters, so only 1,468 came from a later part of a long record. The plan needs 1,500. No check of the queries had started, and no recipe of the second round had a score. |
| 2026-12-23 | **The first check of the written questions failed:** 31 of 200 were bad, and at most 11 are allowed. Claude found 18 bad, Codex 31, and 17 were bad for both. Kappa is 0.65. The filters now change once, for all questions: a wider rule against questions that talk about "this data", and a stronger check in which the model compares the question with the record. A new sample of 200 decides, with the same judges, the same counting and the same limit. The 200 judged records leave the set. | In the pilot, both judges found none of 64 questions bad. That number was too good, because the limit of the automatic check had been set on the same questions. No training run had used the set, and no recipe of the second round had a score. |
| 2026-12-23 | The set may be smaller: at least 10,000 pairs, 1,000 of them with a later part of a record. The plan had up to 15,000 and at least 1,500. The limit for the data work rises from 16 to 26 hours. | The stricter filters accept fewer questions, and checking them takes time. A smaller set with better questions is preferred to new questions. The decision was made after the first check and before the second one. |
| 2026-12-23 | The ablation of the data source counts only pairs with a hard negative that the loss doesn't mask, and cuts both sides to the same number. Arm R has 8,994 pairs instead of 8,996, and its file is registered. | In 904 pairs of Arm R, the loss masks the negative because it may be relevant. In 850 of them, it belongs to the same article as the right passage. Without this rule, Arm R would train with fewer hard negatives than our side. The product refuses two questions of Arm R. The number of our pairs wasn't known yet. |
| 2026-12-23 | The fallback for a second failed check is fixed. Hours that become free buy no more recipes and no more seeds. | The first check had failed, and the second one had no result yet. So this choice can't depend on it. No training run had used the set, and no recipe of the second round had a score. |
| 2026-12-23 | ThreeMonth03/depositarAI#698 may start after stage 3, under the conditions of section 6. | After stage 3, the recipe, the stopping point and the product candidate are fixed, and the ablations choose nothing. The conditions keep its result out of the rest of this study. No recipe of the second round had a score. |
| 2026-12-23 | If the second check passes, the study goes on with at least 8,000 pairs. With fewer, the fallback applies. The target for the data work stays at 10,000. | The protocol didn't say what happens between a passed check and 10,000 pairs. Pairs that passed the check are worth more than titles used as queries. With 8,000 pairs, at least 3,166 are written questions about our kind of data. The second check had no result yet, and no recipe of the second round had a score. |
| 2026-12-23 | Written down: what is fixed before the judging, a failed check of the hard negatives, the screens as the last step, the clock of the 26 hours, and the file names of the test run. The goal of 1,000 later parts replaces the 1,500 of an earlier row. | A review of this page found these points open. The second check had no result yet, and no recipe of the second round had a score. |
| 2026-12-23 | The fallback also applies if the revision misses the bar of its own test, and it applies now. "People only" replaces "Query style". | Before the second check, the revised filters were tested on the 200 judged questions. Of 84 accepted questions, 6 were bad (7%): 2 of 47 in the half on which the filters were chosen, and 4 of 37 in the half that was counted once (11%, 95% interval from 4% to 25%). The bar of about 3% was agreed before this count, but not published. The share is also twice the 5.5% that the check itself allows. The second half wasn't completely new to the author of the filters. At 7%, the second check would still pass in about one of four cases, by luck, so it didn't run. No recipe of the second round had a score. |
| 2026-12-23 | Arm R has 8,936 pairs instead of 8,994. Of these, 8,038 have a hard negative that the loss doesn't mask. | The overlap screens now ran on Arm R too, with the question sets of the second round. They removed 58 rows. As for our set, some of these are random, so that the list doesn't show which rows are close to a question. No recipe of the second round had a score. |
| 2026-12-24 | The hard negatives are checked a second time, although the first check passed with 7 bad of 200. The rule for such a repetition is written down. The values were [fixed in #26](https://github.com/ThreeMonth03/depositarAI-research/issues/26#issuecomment-8021691746) before a judge saw an item. | A review of the finished file found gaps in the rules of the data programs. Closing them changed 330 of the 14,523 rows (2.3%): 9 left the set, and 321 lost or replaced a hard negative or changed their list of known answers. No row was chosen by a verdict of the judges. No recipe of the second round had a score. |
| 2026-12-24 | The hours of all stages, and the time that stays free for stage 4 (6.5 instead of 6 hours), come from the pilot. The budget stays at 110 hours. The training files are registered. | The old hours came from two fits of the first round, with other data. No score of the second round existed yet. |
| 2026-12-24 | The 13 fits of stage 1 that hadn't started yet may run from a list, `embedding/queue-stage-1.toml` (SHA-256 `b82f6cc971e7894ce382bc28d22314a7372073df94cfc530359365191d5f53c8`). The rules for such a queue are written down in section 5. Recipes, seeds, order, code and data stay the same. | On the first day of stage 1, the connection to the training machine broke, and the card was idle for hours. No recipe of the second round had a score, and stage 1 fits every recipe before it scores the first one. |
| 2026-12-26 | Ties are defined (section 3). A second hash fixes the families, languages and targets of the validation set. | A review showed two counter-examples. In an exact tie, rounding gave the new recipe an interval above zero. With other families, the same questions got another interval, and no check noticed. All 17 fits of stage 1 were done, and their top ten results were waiting for grades. Known were the training losses, the times and the number of ungraded results of each recipe. No recipe of the second round had a score. |
| 2026-12-26 | The report gets the scores with the final grades, the sources of the gain, and a list of what wasn't tested (section 7). Undecided results are counted for vector search and for the fusion. | The questions of a strict reviewer. All of this is descriptive and decides nothing. No recipe of the second round had a score. |
| 2026-12-26 | Text only: the source for the range of the learning rate, and the hours of the dearest case (section 5). | The old text named no source, and left out the one case in which the budget is too small. No rule changed. |
| 2026-12-26 | The search uses the recipe order at every stage. A tolerance replaces rounding. Both programs check the validation set. The search checks old scores before reuse. C2 stays if no question can be scored. | A second review found a split tie, a lost lead and a crash. Old scores could still decide after a change. No recipe of the second round had a score. |
| 2026-12-27 | The search checks each score against private copies of its grades and undecided results. Later stages can add judgments. No choice changes. | The restart check rejected the additions that section 1 requires. The scores of stage 1 were known and its choice had been made. Stage 2 was running. |
| 2026-12-27 | The new report program prints six tables. Section 7 says which figures the authors add. The replay with the last grades and the groups of the test gain are exploratory. | The scores of stage 1 were known. These descriptions can't support a claim of section 6. The registered metrics and decisions stay the same. |
| 2026-12-28 | **Written down as the code has it:** how a bootstrap sample is drawn, and the ties between epochs of the projection and between projects (section 3). A tie between seeds now follows the tolerance and the order of all other ties. | A rehearsal of stage 4 with made-up data showed that only the code said this. The rule for projects is from 2026-12-27, and the others are older than the first score of the search. The old code took the first of two equal seeds in the order of a file. |
| 2026-12-28 | **Stricter checks around the test run** (section 3): two calls for each set, one pool for dev before any dev score, a grade for the dataset of each question, only the graded rankings, one commit, one place for the journals, one thread, and each seed exactly once. The journal has the hashes of the grades, of the votes behind them and of each result. Each grade must follow from its votes. A score that was interrupted needs a decision. The scoring code is still the one of 2026-12-26 with the hash `f53124e1b03330d2c2dc7d69a0ff919e0e2d8e7e77c14e247c5900c1ffde0953`. | The rehearsal and a review showed that the programs went on with other code, accepted replaced rankings, grades and results, and corrected the p-values although a seed was missing. The checks can stop a run, but change no number. Because they stand outside the scoring code, the scores of the search stay valid. `embedding.rescore check` compares them again, value by value. |
| 2026-12-28 | **One rule for time and crashes** (section 5). It replaces "a run starts only if its expected time still fits" for stage 4. | This rule and "stages 1 to 4 are never shortened" contradicted each other if stage 4 needs more than 6.5 hours. The program always ran stage 4 to its end. |
| 2026-12-28 | New rules for the answers of the judges, for repairs and for the words of the secondary comparisons (sections 1, 3 and 6). Section 1 now names the third judges and the questions of the public check. A pair with an old grade also gets a third judgment, and keeps its grade. Exploratory. | The rules were open. Each holds for all systems alike, so it favours none. The questions of the public check are those with the registered hash. As for the three rows above, scores of the search on the validation set were known. The second round had no score on dev, on the public check or on the test set, and the test set was encrypted. The primary test, all comparisons, their groups and all registered numbers stay the same. |
