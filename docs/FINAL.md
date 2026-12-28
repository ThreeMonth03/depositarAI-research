# The last stage, step by step

This page has the commands from the end of the ablations to the tables of the report. The
rules and their reasons are in the [protocol](PROTOCOL.md#3-metrics). If a step stops and
this page has no answer, nobody improvises. The coordinator decides, and the decision
gets a row under [Changes](PROTOCOL.md#changes) before the next step.

## Who does what

| Role | Does | Never sees |
| --- | --- | --- |
| Coordinator | Merges the code and `final.toml`, starts the build, decides after a stop | The questions and the grades |
| Keeper | Holds the questions, the grades, the key and the journals, and starts every other command | — |
| Two judges, one Claude and one Codex | Grade the packets of a pool | The system, the rank, an older grade, the other judge |
| Third judges, a new session of Claude and one of Codex | Grade the pairs on which the two differ. Chance divides them | The same, and that they differ |

## Names on this page

| Name | What it is |
| --- | --- |
| `PY` | The words of `python` in `SITE.toml`: Python of the group `cpu`, with nice 19 and at most 8 CPUs. Every command uses the same words, so that the number of threads stays the same |
| `SITE.toml`, `LAB` | The private file and the folder of the search |
| `ROOT`, `PRODUCT` | The folder of `embedding.bv5.fetch`, and the product folder that the [data card](../embedding/bv5/DATA_CARD.md#rebuild-and-maintenance) asks for |
| `PUBLIC` | An empty folder, the same as `public` in the table `[finals]` of `SITE.toml` |
| `RESULTS` | The folder of the results, with one folder of rankings for each result |
| `JOB-dev.toml`, `JOB-public.toml`, `JOB-test.toml` | The file that `embedding.finals` describes, once for each set. That of the test set also has the table `[validation]`, with the current grades of the validation set |
| `HASH` | The first 12 characters of the SHA-256 of `embedding/final.toml` |

All private folders have mode 0700, all files 0600, and none is in a checkout. **The
journals have one place:** `.depositarai-research-journals` in the home folder of the
account. `HOME` is never set to something else, except in step 6. After each command of
steps 5 to 7, the keeper copies the journals to the encrypted archive.

**What the journals are for:** they find accidents, and they make it safe for an honest
operator to start a command again. They can't stop somebody who deletes a journal or
rewrites files on purpose. For that, there are the published commit and hashes.

## 1. Compare the scores of the search (keeper)

The search has ended: `embedding.search run` printed the final recipe, and each ablation
is either scored or left out as the protocol says. The code of this page is on `main`, and
the checkout is clean.

```bash
$PY -B -m embedding.rescore check LAB CHECK     # CHECK is an empty private folder
```

It prints a line for each stage and changes nothing in `LAB`. **Go on** if the status is 0:
then `different` is empty in every line, and both hashes under `scorers` are the one in the
protocol. **Stop** if a value differs. Then the coordinator gets the lines. They have no
question.

## 2. Make the public check (keeper)

```bash
PYTHONPATH=PRODUCT:. uv run --group cpu --group data \
  python -B -m embedding.public_check ROOT PUBLIC
$PY -B -m embedding.inputs PUBLIC/corpus.json PUBLIC/questions.json PUBLIC
```

The first command compares the files with their registered hashes, and the questions and
counts with `round2.toml`. The product folder must have the registered content. **Stop** if
it refuses. It leaves no file then, and it may be repeated. The keeper saves what it
prints for the report. It must have 104 questions, 43 in English and 61 in Japanese, and
the names of the 26 topics without a relevant dataset. It also names the 13 datasets that
the product refuses, with their 14 grades.

The sources are public, at one fixed
[revision](https://huggingface.co/datasets/mpkato/ntcir_data_search/tree/ecf8ed660fc228f4279d58591cd5655b5dc0ebc3)
of the organisers' page. `embedding.bv5.fetch` has downloaded them for the training set:

| File there | Name in `ROOT` | Licence |
| --- | --- | --- |
| `data_search_2_e_test_topics.tsv`, `data_search_2_j_test_topics.tsv` | `ntcir-e-test-topics.tsv`, `ntcir-j-test-topics.tsv` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `data_search_2_e_test_qrels.txt`, `data_search_2_j_test_qrels.txt` | `ntcir-e-test-qrels.txt`, `ntcir-j-test-qrels.txt` | CC BY 4.0 |
| `data_search_e_collection.jsonl.bz2` | `ntcir-e.jsonl.bz2` | Data.gov: the licence in the field `attribution` of each record |
| `data_search_j_collection.jsonl.bz2` | `ntcir-j.jsonl.bz2` | e-Stat: its [terms of use](https://www.e-stat.go.jp/terms-of-use), compatible with CC BY 4.0 |

Some records of Data.gov have no open licence. The set is only used here and not published.

## 3. Build the final models (coordinator)

The keeper gives the SHA-256 of both question files. That of the test set comes from the
note that was made when the set was encrypted. Without this note, the keeper decrypts into
a pipe to `sha256sum`, and no plain file is written.

```bash
$PY -B -m embedding.finals build SITE.toml TEST_SHA256 DEV_SHA256 > CANDIDATE
```

Status 2 with "grade" means that the projection has new results. The keeper grades them as
in step 5, but with the validation set in `SETS.toml`. Then the coordinator starts the same
command again. After any other error, the same command goes on from the finished files.
**Stop** at "failed twice".

## 4. Fix the plan (coordinator)

1. Read `CANDIDATE`: the final recipe is the one that the search printed, `[results]` has
   `test.json`, `dev.json`, `dev-fp32.json`, `public.json` and, with a scored ablation,
   `stage-5.json`. `[groups]` has 1 primary comparison, 11 with the baselines and one for
   each scored ablation. If the C2-chunk recipe stayed, there are 9 instead of 11.
2. Copy it to `embedding/final.toml` and merge it. A build that failed never replaces it.

From here on, `final.toml`, `round2.toml` and the scoring code don't change. The scoring
code is `score.py`, `metrics.py`, `inputs.py`, `bm25.py` and `prompts.py`. The keeper uses
one clean checkout of this commit for all further steps and pulls nothing into it, because
a run goes on only with the commit that started it.

## 5. Score dev and the public check (keeper)

Before the first call, the archive of `llama-server` has the hash `llama_cpp_cpu_sha256` in
`round2.toml`.

**First call:** all three write their rankings and end with status 3. No score exists yet.

```bash
$PY -B -m embedding.finals run JOB-dev.toml RESULTS/dev.json
$PY -B -m embedding.finals run JOB-dev.toml RESULTS/dev-fp32.json
$PY -B -m embedding.finals run JOB-public.toml RESULTS/public.json
```

**Grading:** one pool for both rankings of dev. The public check has all its grades. In
`SETS.toml`, both `[set]` and `[known]` are dev.

```bash
$PY -B -m embedding.pool SETS.toml POOL \
  RESULTS/dev-HASH/rankings.jsonl RESULTS/dev-fp32-HASH/rankings.jsonl
```

"every result has a grade" means that there is nothing to grade. Otherwise:

1. A judge gets one file of `POOL/packets` and the
   [guide](../embedding/judge-guide.zh-TW.md), and nothing else. `POOL/map.json` stays with
   the keeper.
2. Each judge answers with a list, with one entry for each pair:
   `{"pair": "0a1b2c3d", "grade": 2, "reason": "..."}`. The grade is 0, 1, 2 or `null`.
   The answers go into `POOL/claude` and `POOL/codex`.
3. The keeper copies the files with the grades, and merges the votes. They go into
   `grades.jsonl` in the folder of the grades, so each set has a folder of its own. Each
   pool has a name of its own:

   ```bash
   $PY -B -m embedding.merge_votes SETS.toml POOL
   ```

   If a pair is missing, repeated or has another grade, the program stops. Then a new
   session of the same judge grades the whole packet.
4. If the judges differ, the program has packed these pairs without a vote in
   `POOL/third-claude` and `POOL/third-codex`. The answers go into
   `POOL/third-claude-out` and `POOL/third-codex-out`. The same command then adds the new
   grades to the files of the set. The old pairs are judged in the same way, but no old
   grade changes. `POOL/agreement.json` has what the judges say now, for the report.
5. When all grades are there, start this command once more. It compares them with the answers
   of the judges and changes nothing. `embedding.finals` doesn't do this: it only checks that
   the two grade files agree with `grades.jsonl`.

| Votes | Result |
| --- | --- |
| Two are equal | This one, also if both are `null` |
| 0, 1 and 2 | 1 |
| One `null` and two different grades | The lower grade |

**Second call:** the same three commands. If there are new grades, both commands for dev
also get the files behind them, and the journal keeps their hashes:

```bash
$PY -B -m embedding.finals run JOB-dev.toml RESULTS/dev.json \
  --grading POOL/map.json POOL/*/*.json
```

Each command prints its score and ends with status 0. Status 3 means that a grade is
missing. Any other status is a **stop**, and the message says where to look.

## 6. Rehearse the test run (keeper)

**Nothing is decrypted in this step, and no file here names the sealed set.** Copies of the
validation questions and of their grades take its place.

1. Clone the repository into a new folder. In its `embedding/round2.toml`, give the hash of
   the validation set the name "test". In its `embedding/final.toml`, set
   `settings_sha256` to the hash of this file, and `questions` under `[test.sha256]` to
   that of the validation questions. Commit both. Nothing else changes.
2. Take a new private folder as `HOME`, and another one, `TRY`, for the results. Copy
   `stage-5.json` into `TRY` if `final.toml` lists it. Copy the questions and all grades of
   the validation set into a third one. `JOB-rehearsal.toml` is `JOB-test.toml` with these
   copies in `[set]`. `WRITERS.json` lists the validation questions here.
3. Run these commands. If the pool has pairs to grade, grade them as in step 5. In its
   `SETS.toml`, `[set]` has the copies, and `[known]` is dev, which has all its grades.

| Command | Status |
| --- | --- |
| The three commands of step 5, first call and second call | 3, then 0 |
| `embedding.finals run JOB-rehearsal.toml TRY/test.json` | 3 |
| `embedding.pool` for `TRY/test-HASH/rankings.jsonl`, and `embedding.merge_votes` | 0. "every result has a grade" is fine, too |
| `embedding.finals run JOB-rehearsal.toml TRY/test.json`, with `--grading` if there are new grades | 0 |
| `embedding.title_words`, `embedding.holm` and `embedding.report`, as in steps 7 and 8 | 0 |

The report must have the table "Test gain". The table "Final grades" isn't available yet,
because step 8 makes its scores. Don't start that program earlier.

4. Check that the validation set has enough graded pairs for the pool of the test set. In
   `SETS.toml`, `[set]` has the copies, and `[known]` is the validation set, as it will be
   for the test set. `EMPTY` is an empty private folder, and nothing is written into it.

```bash
$PY -B -m embedding.pool SETS.toml EMPTY TRY/test-HASH/rankings.jsonl --questions 300
```

**Go on** if all commands ended with the status above, and this one with 0. If it says that
the known set is too small, **stop**. The coordinator decides while the set is still
encrypted. After a repair, repeat the whole step with a new clone, a new `HOME` and new
folders. Keep the journals of every try.

## 7. Open the test set (keeper)

Before the first command, all of this is true:

- the rehearsal passed with the commit that is checked out now;
- a new private folder `TEST` has copies of `dev.json`, `dev-fp32.json`, `public.json` and,
  if it is listed, `stage-5.json`;
- `HOME` is the normal one, and its journals have the scores of step 5;
- the file for the grades of the test set is empty, that for undecided results is
  `{"turns": {}}`, and there is no `grades.jsonl` beside them.

Then the keeper decrypts the questions, and:

```bash
$PY -B -m embedding.finals run JOB-test.toml TEST/test.json          # status 3
$PY -B -m embedding.pool SETS.toml POOL TEST/test-HASH/rankings.jsonl
# Grade as in step 5. In SETS.toml, [known] is the validation set.
$PY -B -m embedding.finals run JOB-test.toml TEST/test.json \
  --grading POOL/map.json POOL/*/*.json                              # the only score
$PY -B -m embedding.title_words JOB-test.toml \
  TEST/test-HASH/rankings.jsonl TEST/test.json > TITLE_WORDS
$PY -B -m embedding.holm TEST > HOLM
```

## 8. Print the tables (keeper)

```bash
$PY -B -m embedding.rescore final LAB JOB-test.toml
$PY -B -m embedding.report LAB --finals TEST --set JOB-test.toml \
  --writers WRITERS.json --journal JOURNAL > TABLES     # --journal for each file
```

The journals of the rehearsals belong to the command, too. **The report is complete** when
no line of `TABLES` says "not available".
[Section 7](PROTOCOL.md#7-the-report-always-contains) says what the authors add. They get
`TABLES`, `TITLE_WORDS`, `HOLM`, the results and the counts of the grading.

Last, the keeper puts the rankings, the grades, the answers of the judges and the journals
into the encrypted archive, opens it once to compare the hashes, and only then deletes the
plain questions, `TEST/test-HASH` and the folders of the pools.

## What may be repeated

| What happens | What to do |
| --- | --- |
| A command crashes, or the connection breaks | The same command again, as often as needed. The journal has each start |
| A result has no grade | Grade it as in step 5, then the same command |
| "the run that began to score at ... has no result" | Stop. The keeper tells the coordinator the last lines of the journal and the names of the files in the folder of the run, but no value. After a row under "Changes", the keeper starts the run once with `--repaired` and the same `--grading`. It takes the score that is in the folder of the run. If there is none, it scores the same files again. It refuses other files |
| "the grades aren't those of grades.jsonl" | The merge was interrupted, or a file has changed. Start `embedding.merge_votes` again with the same pool, then the same command. If one of them still refuses, stop |
| "another commit has started this run", because the program had an error before the test had a score | The coordinator merges the repair with a row under "Changes". The scoring code, `round2.toml` and `final.toml` don't change. The keeper repeats step 6 and starts the run once with `--repaired` |
| A program of step 8, `embedding.title_words` or `embedding.holm` has an error | Repair it and repeat the command. They only read the score |
| The program says that rankings, grades, a result or a plan isn't the one in the journal, or that the journals here don't have a result | Stop. Something isn't in its place. Never edit a journal or a result to get past this |

**Never, whatever the numbers are:** another score of the test set once the journal has the
hash of one, a new grade for a pair that has one, a second opinion on a complete answer,
another recipe or baseline, a change of `final.toml` after the first line in the journal of
the test set, or a report that leaves out a planned comparison.
