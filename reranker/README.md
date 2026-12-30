# Train the reranker with whole lists

**Stopped in December 2026.** The second part of the gate said no, so no model was trained. The loop of `fit` ran
only on a processor, with a few short lists, and never on a graphics card. The
[report](https://github.com/ThreeMonth03/depositarAI-research/blob/main/reports/reranker-lists.md)
has the results, and the
[data card](https://github.com/ThreeMonth03/depositarAI-research/blob/main/reports/reranker-lists-data.md)
the search texts, grades and verdicts.

The product ranks its first results with a small model of NVIDIA. This folder trains it on
public records. A larger local model, the **teacher**, writes search texts for them and grades
the first twenty results of each. The reranker then learns to order whole lists.
[Issue 51](https://github.com/ThreeMonth03/depositarAI-research/issues/51) has the reasons, the
rules and the results.

The settings of the lists are in [`lists/lists.toml`](lists/lists.toml), those of the model and
its training in [`trial.toml`](trial.toml). The rules under `[gate]` were written down before the
first grade. Without all of them there is no training.

## Files of a run

| File | What it has | Written by |
|---|---|---|
| `pool.jsonl` | the public records in the texts of the product | `pool` |
| `texts.json`, `texts.npy` | the chunks of all records and their vectors | `pool`, `embedding.encode` |
| `drafts.jsonl` | every reply of the teacher to "write a query" | `queries` |
| `queries.jsonl`, `refused.jsonl` | the good queries, and the others with a reason | `queries` |
| `cleared.jsonl` | the queries that aren't near one of our own questions | the keeper |
| `lists.jsonl` | twenty candidates for each query | `search` |
| `grades.jsonl` | a grade for each pair: 0, 1, 2 or none | `grade` |
| `scores.jsonl` | what the untrained reranker says | `rank` |
| `check.json`, `judged.json` | the two parts of the gate | `gate` |
| `choice.json` | which run goes on to the public test | the operator |

## Commands

Work offline, with the packages of the groups `cpu` and `data`, or `train` where a card is
needed, and with the product folder of the [data card](../embedding/bv5/DATA_CARD.md) in front.

- `$ROOT` has the files of the release `b-v5`.
- `$RUN` is an empty folder with mode 0700, outside of the checkout.
- `$R07` is the seed-1 checkpoint of the B-v5 model card, `$BASE` the folder of its base model.
- `$NVIDIA` has just the six files of `trial.toml`. Read the pinned Python file there before you
  load it.

Follow the licences: OpenMDW 1.1 and Llama 3.2 for the reranker, Apache 2.0 for the teacher, and
those of the sources in the data card.

First the records. This needs no teacher. The second command needs a card, and
took 19 minutes on a GTX 1080 Ti.

```sh
python -B -m reranker.lists.pool "$ROOT" "$RUN"
python -B -m embedding.encode "$RUN/texts.json" "$R07" "$BASE" "$RUN/texts.npy" \
  --device cuda --batch 32 --limit 384
```

Then the teacher. `ANSWER_ADDRESS` is an Ollama server that has the model of
`lists.toml`. With `--limit` each step stops early. The same command without it
goes on from there, also after a stop in the middle. `--dry` asks nothing.
Start with a pilot of 60 queries, and read some of `refused.jsonl` before the
full run. If the time ends, `grade --dry` says how many lists from the start are
complete. Cut `lists.jsonl` to these. A shorter run would have made the same ones.

```sh
export ANSWER_ADDRESS=http://localhost:11434
python -B -m reranker.lists.queries "$RUN" --limit 60
python -B -m reranker.lists.search "$RUN" "$R07" "$BASE" "$NVIDIA"
python -B -m reranker.lists.grade "$RUN"
```

The keeper compares the queries with our own questions, on a machine that has them. `$REFS` has
one JSON object with a `query` on each line. The step writes `cleared.jsonl` and prints two
counts. All later steps use only these queries.

```sh
python -B -m reranker.lists.screen "$RUN" "$REFS"
```

Now the gate. `draw` writes one packet for each of two blind judges into `$RUN/judges`. They put
their answers into `verdicts.jsonl` beside it. Each item has the name of its draw, so `count` takes
no answers to other pairs.

```sh
python -B -m reranker.lists.rank "$RUN/lists.jsonl" "$NVIDIA" "$RUN/scores.jsonl"
python -B -m reranker.lists.gate check "$RUN"
python -B -m reranker.lists.gate draw "$RUN"
python -B -m reranker.lists.gate count "$RUN"
```

`check.json`, `judges/drawn.json` and `judged.json` name the files that they have seen, and the
next step refuses any other. So after a change, for example of `cleared.jsonl` or of a packet, the
gate starts again. The product rounds scores to four digits, and two equal ones never count as a
wrong order of the untrained reranker. The teacher must win clearly: of 60 common decisions at
least 39, because fair coins give 38 or more in 2.6 % of all cases.

## Training

It needs one GTX 1080 Ti that nothing else uses. First each recipe runs with the first seed.

```sh
python -B -m reranker.lists.fit "$RUN" "$NVIDIA" "$FIT" pilot 12122026
```

`$FIT` is a folder for this one run. The same command goes on after a stop, from the last state
in that folder. After every 230 lists, and at the end, the program saves itself and prints one
line. This is the curve:

| Field | What it means | Good |
|---|---|---|
| `loss / untrained loss` | for the last 100 lists, the loss as it is now and with the untrained scores | falls below 1 |
| `gain in nDCG@10`, `interval_95` | on the lists for choosing, against the untrained model | above 0 |
| `mean change of a score` | how far the scores moved. The product also uses the scores themselves | small |
| `relevant` | how many records of grade 2 and of grade 0 pass the two score limits of the product, before and after | 2 stays, 0 doesn't grow |
| `shift/zh`, `shift/en` | the same with its sign, for each language. The product mixes both | nearly equal |
| `hours`, `hours left` | time so far, and an estimate | |

Before the curve, after 20 lists, one line has the seconds for a list, the hours for the whole run
and the most memory that it used. The program ends there if the model hasn't changed, or if the run
would take more than 8 hours. It also ends if a list gets other scores in its second pass than in
its first.

A run ends early if the loss of the last 100 lists is more than 1.5 times the untrained one, or if
nDCG@10 is more than 0.02 below the untrained model at two points in a row. Then the last line
says why, and the run can't go on. `relevant` and `shift` stop nothing. If they change much, the
weight that keeps the scores near the untrained ones (`anchor`) is too small. The curve never picks a checkpoint: only the end of a finished
run counts.

The recipe with the higher `gain in nDCG@10` at its end gets the two other seeds. The middle one of
its three runs goes on to the public test. Write the choice down first, with the last
`checkpoint_sha256` of that run. Before that, `rank` refuses every trained model there. It never
takes a run that ended early.

```sh
echo '{"checkpoint_sha256": "..."}' > "$RUN/choice.json"
python -B -m reranker.lists.rank "$RUN/lists.jsonl" "$NVIDIA" "$SCORES" \
  --split test --checkpoint "$FIT/step-NNNNNN.pt"
python -B -m reranker.lists.compare "$RUN" test "$SCORES"
```

## Known limits

- The public records say less than those of our catalog. No file has a name or a
  text of a PDF, and only the Taiwanese portal names the columns.
- A list has only records in the language of its query. In the pool, a language is also a
  portal: the Chinese records are all from Taiwan's, the English ones from DataCite and data.gov.
  The product searches one catalog with both languages. The training says nothing about the order
  between them, and `shift` only warns if the scores of one language move away.
- The parts for training, choosing and testing have different publishers, and no training list has a
  record of the others. So some training lists have fewer than twenty records. The lists for choosing
  and testing do have records of publishers from the training.
- Queries with half of their words in common with a query for choosing or testing aren't used in the
  training. Every query has both languages, so this also compares across them. It can't see the same
  subject in other words, or a query that asks for a part of another one.
- DataCite has only seven small repositories here. So the English lists for choosing and testing come
  more often from data.gov than those for the training.
- The reranker reads 512 tokens. Longer passages end there for the teacher and the judges, too. This
  is every fifth English one. What comes later has no effect, here or in the product.
- BM25 is a copy without the full stemmer and the synonyms of the site.
- The writer shares the taste of the grader, because both are one model. The two
  judges and our own questions have to show that the grades are right.
