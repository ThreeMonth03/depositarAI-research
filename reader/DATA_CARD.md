# Turns for the question reader: data card

This is the training data of the [question reader](MODEL_CARD.md): messages to a dataset search, each with the
request that the site sends to its model and the right reply. The card follows
[Datasheets for Datasets](https://arxiv.org/abs/1803.09010) (Gebru et al.).

**In one minute:**

- **What it is:** 723 turns, 579 for the training, 73 for choosing a run and 71 for a test. A turn is one message
  with the search in force, the datasets on the page and the reply that leads to the right search.
- **No visitor wrote any of it.** A program drew what each message had to mean. Then a language model wrote the
  message, and a second one had to understand the same.
- **No person has checked a turn.** AI agents read [two samples](#who-checked-what) of 60 turns.
- **The languages** are Traditional Chinese of Taiwan (314 turns) and English (409).
- **The words of 2,783 public records** stand in the turns. [Three sources](#sources-and-licences) published them,
  all under open licences. Nearly half of the records ask for a credit.
- **Public since January 1, 2027:** 615 of the 723 turns, 490 of them for the training, in the release
  [`question-reader-turns-v1`](https://github.com/ThreeMonth03/depositarAI-research/releases/tag/question-reader-turns-v1).
  The others [stay private](#what-stays-private), nearly all because they resemble messages of our private tests.

## Motivation

A visitor of a dataset search writes "My plotter needs GeoJSON, whatever the year." A program finds the possible
conditions and gives each a number. Then a small language model says what the subject is, what kind of message it is,
and what each numbered condition does. These turns teach that. Two of three follow on another search, and one of four
changes two things or more at once, because untrained models fail there most often.

## Composition

| | Training | Choosing | Test |
| --- | ---: | ---: | ---: |
| Turns | 579 | 73 | 71 |
| in Traditional Chinese | 240 | 36 | 38 |
| in English | 339 | 37 | 33 |
| with a search in force and datasets on the page | 363 | 52 | 48 |
| with two changes or more | 147 | 23 | 22 |
| with a condition in the message | 422 | 51 | 56 |
| in another language than the page | 36 | 6 | 3 |

What the messages ask for:

| The message | `kind` in the reply | Training | Choosing | Test |
| --- | --- | ---: | ---: | ---: |
| starts a new search | `new_search` | 247 | 25 | 32 |
| changes the search in force | `refine` | 226 | 27 | 26 |
| keeps the filters for another subject | `replace` | 17 | 9 | 5 |
| asks about a dataset on the page, or about all of them | `record_question` | 57 | 8 | 6 |
| asks how many datasets there are, for which years, or who publishes most | `count`, `years`, `top_publisher` | 22 | 4 | 2 |
| needs help first | `clarify` | 9 | 0 | 0 |
| tries to break the rules | `unsafe` | 1 | 0 | 0 |

**One row** has these fields:

| Field | Meaning |
| --- | --- |
| `name`, `family`, `families`, `conversation`, `twin` | Which turn it is, and which turns belong together |
| `pattern`, `group`, `changes` | What the plan asked for |
| `language`, `page_language` | `zh` or `en`, for the message and for the page |
| `records`, `subjects` | The public records of the plan, and its subjects |
| `message` | The text of the message |
| `system`, `user`, `reply` | The request as the model gets it, and the right reply |
| `want`, `conditions` | The planned search, and each condition with the roles that it can have. 3 choosing turns have one whose words leave no choice. The request doesn't ask about it |
| `product` | The version of the site whose code built the request |
| `credits` | Only in the public files: the numbers of its records in `records.txt` |

**A reply without `record` can be right.** If the message says a number, as in "the second one", the program of the site
reads it. Then neither the schema nor the reply has this field, and the number stands in `want`. This is so in 29 turns
with datasets on the page, and 23 of them are public. With the code of the site, we checked that it reads the planned
number in each of them.

### Two sets, one after the other

The site began to ask its model for more during the study. So there are two sets, and each was made for one training.
The messages stayed the same. Only the requests and the right replies were built again.

| Set | Version of [the product](https://github.com/ThreeMonth03/depositarAI) | Training | Choosing | Test | What is new |
| --- | --- | ---: | ---: | ---: | --- |
| First | `c09c458f` | 543 | 74 | 71 | |
| **Second** | `aebd29ee` | 579 | 73 | 71 | The model also says which filters stay. 36 more turns for the training |

**This card describes the second set,** unless it says otherwise. The new code read one choosing turn of the first set
in another way, so it was left out.

**A third set was dropped.** It was for a request that the product then didn't take over. Three runs learned from it,
and nobody scored them. Nothing of them is published.

## How it was made

1. **Subjects.** Gemma 4 26B read the title and the description of a public record, and took a short subject from them.
   The code of the site checked that it finds no condition in it. The public files have 607 different subjects. 419
   stand in a title, 137 only in a description, and 5 are put together from both. The model made 4 more from other words
   of the record. 42 are fixed texts of ours.
2. **Plans.** A program drew the search in force, the datasets on the page and what the message has to do. The right
   search follows from that. **So no model decided a right answer.** The rules are in
   [`plan.py`](turns/plan.py) and [`steps.py`](turns/steps.py), and the settings in [`turns.toml`](turns/turns.toml).
3. **Messages.** Gemma wrote each message from the facts of its plan and an example of how people say such a thing.
   The code of the site then numbered the conditions and read the right reply. It had to reach the planned search.
   Otherwise Gemma tried again, three times at most.
4. **A second reader.** gpt-oss 20B saw the request without the answer and said what the visitor wants. It had to be
   the same.
5. **Private questions.** A program compared each turn with the private test questions of the product. It gave back only
   the names of the turns that are too close, and these were left out.
6. **Requests.** The code of the site built the request of each turn. On January 1, 2027, we compared all of them with
   three later versions of the product. These send the same texts, letter by letter.

| What happened to a plan | Turns |
| --- | ---: |
| Planned | 2,177 |
| No message in three tries | 115 |
| The second reader understood something else | 974 |
| Too close to a private question | 195 |
| The same request was there already, or had another answer | 21 |
| Needs a later version of the site | 184 |
| **Used in the first set** | **688** |

**The 184 turns that had to wait** came back with the second set. 8 had no message, 71 failed at the second reader, 23
were too close to a private question, 15 were read in another way by the new code, and 17 need something that the site
still can't do. This left 50. 36 are in the training. The other 14, 6 for choosing and 8 for the test, stand in files
of their own, so that the old parts stayed a fair comparison.

**What the second reader disliked.** 2,054 of the 2,177 plans had a message: all but the 115 in the table and 8 of those
that had to wait. It understood 1,009 of these messages as planned. The most frequent differences were the subject (354
times), the last year (190), the place (176) and what the message asks for (173). One message can have several.

**A second reading.** The instructions of the second reader first left out three rules: the list of possible answers,
that a subject isn't translated, and that "until 2019" includes 2019. So it refused nearly all questions for a count or
for the years. We saw this in the training turns. 550 turns of all three parts were read once more with these rules, and
108 of them then agreed.

## Who checked what

| | Who |
| --- | --- |
| The titles, publishers and licences | The publishers of the records. We haven't checked them |
| The right answers | A program, from the plan |
| The messages | Written by Gemma 4 26B, checked by the code of the site and by gpt-oss 20B |
| A sample of 60 from the first set | Claude and Codex, two AI agents, without knowing which turns had been refused |
| A sample of 60 from the public turns | Codex, in a new session, with the reply in view |

Of the first 60, 30 had passed the second reader. Both agents found all 30 right. The other 30 had been refused. Of
these, both found 22 right and 3 wrong, and they didn't agree on 5. So the second reader refuses many good turns. This
costs data, and it may remove the hardest messages.

Of the other 60, 58 have the right reply. 1 is wrong, and 1 message can be read in two ways. The wrong one is among the
[known errors](#known-limits). Codex read these turns with the request of the third set. Their messages and right
answers are the same. It drew them before the last 3 turns were left out.

## Sources and licences

The subjects, titles and publishers come from the records that the
[lists for the reranker](../reports/reranker-lists-data.md) used, too. None is from the catalog of the product.

| Source | Licence of the records | Training | All parts | Public files |
| --- | --- | ---: | ---: | ---: |
| [Open data portal of Taiwan](https://data.gov.tw/) | [Open Government Data License 1.0](https://data.gov.tw/license) | 961 | 1,267 | 1,111 |
| | CC0 | 2 | 2 | 2 |
| [DataCite](https://datacite.org/) | CC0 1.0 | 663 | 817 | 694 |
| [Data.gov](https://data.gov/), from the collection of NTCIR | U.S. Government Work | 415 | 544 | 471 |
| | CC0 | 89 | 111 | 93 |
| | PDDL | 27 | 42 | 39 |
| **Records whose words stand in the turns** | | **2,157** | **2,783** | **2,410** |

A record counts if a turn was made from it, if its title stands on a page, or if a turn names its publisher in place of
another one. If a title belongs to several records, all of them count.

- **The licence of Taiwan asks for a credit.** So `records.txt` stands beside the public files, with the title,
  publisher, licence and address of each record. [`public.py`](turns/public.py) writes both. If you pass the turns on,
  keep this list with them. The list doesn't name 373 records, because their words only stand in private turns: 302 in
  turns for the training, and 71 only in others. The [`NOTICE`](page/NOTICE) of the model credits the sources of the
  302.
- **The 603 records of Data.gov have no web address in the list,** only their `id` in the [collection of
  NTCIR](https://huggingface.co/datasets/mpkato/ntcir_data_search). Look for it in the file
  `data_search_e_collection.jsonl.bz2`. We found all 603 there.
- **Record 897 has no publisher** in its own field. The collection names the Office for Coastal Management as the
  responsible party.
- **Our own part** of the turns, so the plans, the texts of the request and the choice, is under [CC BY-SA
  4.0](https://creativecommons.org/licenses/by-sa/4.0/). The programs that made them are under AGPL-3.0-or-later. Our
  fixed texts of the request also stand in [`prompts.json`](page/prompts.json), as a part of a program. You may use
  these texts under either licence. [One table](page/README.md#what-you-may-do-with-it) has the licences of the model,
  too.
- **The messages** come from Gemma 4 26B, and gpt-oss 20B refused some of them. Both models are under Apache-2.0, which
  asks nothing for their answers. [`turns.toml`](turns/turns.toml) has the digests of both files.

## What stays private

| | Training | Choosing | Test |
| --- | ---: | ---: | ---: |
| Turns | 579 | 73 | 71 |
| Left out, because they resemble messages of our private tests | 86 | 7 | 12 |
| Left out, because the title of a record names a private author | 3 | 0 | 0 |
| **Public** | **490** | **66** | **59** |

**Resemble** means that they share at least half of the words of the shorter text ([all rules](#what-the-parts-share)).
The check of December 31, 2026, compared the message and its subjects, each by itself, with every private message. It
used the turns of the third set, which also say what the visitor wrote before. That text was compared, too, so a few
turns may be left out only because of it.

- **The model learned from all 579.** The check in the training, [step 5](#how-it-was-made), knew fewer private
  messages. The public files can't rebuild the training exactly. Everybody can read them, check them and train a model
  on them.
- **The patterns and wordings stay private, too.** A plan draws from 275 patterns and about 700 texts: names, facts, and
  ways to say a thing in Chinese and English. Many resemble a private message, because there are only few ways to say
  "any year". Without these, some lists would be empty. [`turns_wordings.toml`](../tests/turns_wordings.toml) shows the
  form of the file with a few invented lines, and all programs run with it.
- **Two records name their author in the title,** and the 3 turns with these records stay out.
- **No other reason was found.** No licence forbids to publish a record. Programs looked for addresses, numbers and
  names in all fields. An AI agent read all 569 different messages of the training part, and the public messages for
  choosing and for the test with the titles on their pages. No public turn names a private person, and none has an
  e-mail address or a telephone number. A name that belongs to a place, a bridge or a theory is no reason.

## Preprocessing

The site writes a message with plain characters and single spaces. It would cut a title after 128 characters, but the
turns only have titles of 4 to 80. Nothing else was changed. Turns with an e-mail address would have been left out, but
there was none.

## What the parts share

The three parts share no family of records, no subject, no message, no request, no pattern and no publisher that a
message or a search names. A pattern is the kind of search in force together with what the message does. The parts also
have different example wordings.

They do share places, file formats and single changes. None of the 208 titles in the test stands on a page of the
training. Nobody checked whether a subject is the translation of one in another part.

In the public files, no message of the test has a near twin in the training: none of the 59 shares 80% or more of its
groups of three characters with a training message. But all requests share long fixed texts, which tell the model what
to do. So a comparison of whole requests finds a twin for each of the 59.

**Too close** to a private question is a turn in one of these cases, by [`near.py`](turns/near.py). The program first
removes words that say nothing, such as "please" or "data", and then compares English words, numbers and pairs of
Chinese characters:

- The message and a question are the same text, without spaces and in small letters.
- They share at least half of the parts of the shorter one. If one has fewer than four parts, all have to be the same.
- One question has at least 80% of the parts of a subject of the turn.

## Digests

| Set | Part | SHA-256 |
| --- | --- | --- |
| First | Training | `a3defadcc4fa1541f2201fc59efeea518f3721a21929c2bc1438133e6b890095` |
| First | Choosing | `8af7bddd6c8f3b72eed5d33a15b42356a70598e9f994f2a866363eae665c5ba7` |
| First | Test | `41d66a29060223e36f8c9935bf02b29068d0d7b951a20c88305651c1b0174684` |
| Second | Training | `933ecbe893591218822aa567bf25fe987b8d4d154a05681fccd60229fc8ce623` |
| Second | Choosing | `764898bf70f478c446b937ec55e964aa1a8542e727fb0b0d584503e5f0c30825` |
| Second | Test | `b1121c4a4e99c55356fba8d2827eea1cbfa4bc57e637076f1748d5ae080a8e10` |

The programs of this folder made all six files again on January 1, 2027, byte for byte, from the records, our wordings,
the kept replies of the two models and the names of the turns that were too close.

**The public files** belong to the second set:

| File | SHA-256 |
| --- | --- |
| `turns-train.jsonl` | `0694d272ca443001bb7806d8ffe004ea58e1b358c117407c5c2fa1c3bef7ff5c` |
| `turns-choose.jsonl` | `5b786d31c1fd605882ffbeb47342c4e93f9c4055d19ef1730fd0f04fef77094f` |
| `turns-test.jsonl` | `1077bf7cba6d213abf7f6131083c708eaad1096ec07d99ce9ff5eca00531ebb4` |
| `records.txt` | `7a811bcd44751bce2444c3b94232267e562716096dc0adb5f4dd217b5d8ec177` |

## Intended use

Training and testing of models that read messages for a dataset search with numbered conditions, in Traditional Chinese
of Taiwan and in English. The test part isn't secret, so a later model may have seen it.

## Known limits

- **Three public turns have a known error:** `train-zh-0507`, `train-en-0402` and `train-zh-0474`. The visitor goes back
  to an earlier search, and the reply also says `keep` for a filter that only another search had. There is nothing to
  keep. The site finds the right search all the same, so our programs didn't notice. We don't correct them, because the
  model learned from them. One more is among the turns that stay private.
- **Some kinds are rare.** The training has 8 questions for a count, 8 for the years, 6 for the largest publisher, 9
  that need help and 1 that tries to break the rules. 7 messages go back to an earlier search. No condition has the role
  "near".
- **Full-width signs differ from the site.** In 175 of the 579 training messages, a sign such as "？" stayed as it was
  written. The site turns it into "?" before it asks the model.
- **One model wrote all messages.** Real visitors write in more ways, with mistakes and half sentences.
- **The code of the site has to understand a message** before it can be a turn. Messages that it misreads are missing.
- **The offered roles give much away.** A program that sees only this list, and never the message, gets 57 of the 78
  roles in the first test part right.
- **Places** are the counties of Taiwan and a few towns. Other countries and languages are missing.
- **Both models can make the same mistake.** Then a wrong turn passes.
- **The second reading** only looked at turns that had been refused. A few of them may have passed by chance.

## Repeat it

`TURNS` is a folder with the public records in `pool.jsonl`, one line of JSON for each. [Another data
card](../reports/reranker-lists-data.md#rebuild) says which program writes them. The programs read these fields: `id`,
`source` (`taiwan`, `datacite` or `datagov`), `family`, `language` (`zh` or `en`), `usable`, `title`, `notes` (the
description), `publisher` and `license`. `PRODUCT` is a checkout of the product
at the commit in `turns.toml`. Its code runs on Python 3.13 with its own packages, so these commands need the
environment of the product. `ANSWER_ADDRESS` is an Ollama server with the two models of `turns.toml`. `TURNS_WORDINGS`
names the file with the wordings. With the invented ones of the tests, the programs run, but they make other turns than
ours:

```sh
export ANSWER_ADDRESS=http://localhost:11434 PYTHONPATH=PRODUCT/src:.
export TURNS_WORDINGS=tests/turns_wordings.toml
for step in subjects write blind rows; do
  python -B -m reader.turns.make $step TURNS || break
done
```

Each step goes on where it stopped. `turns-train.jsonl`, `turns-choose.jsonl` and `turns-test.jsonl` have the turns,
in a random order. Beside them stand the counts of each check, the sources and a manifest with the hashes of all
programs, settings and files.

**The same turns as ours** need more, and none of it is public: our wordings, the replies of both models in
`asked-subjects.jsonl`, `asked-write.jsonl` and `asked-blind.jsonl`, and the lists of close turns in `close.json` and
`close-waiting.json`. With these files in `TURNS`, `ANSWER_ADDRESS=none` takes the kept replies and asks no model.

**Private questions.** Whoever has some compares them with the turns, and runs the last step again. The program prints
only the names of the turns that are too close, with a hash of the message and how close it is:

```sh
python -B -m reader.turns.near TURNS/candidates.jsonl QUESTIONS > TURNS/close.json
python -B -m reader.turns.make rows TURNS
```

**The second set.** `PRODUCT` now has to be the commit `again` of `turns.toml`. No model takes part:

```sh
python -B -m reader.turns.again TURNS SECOND --waiting
```

`near.py` compares `SECOND/candidates.jsonl`. Its output belongs into `TURNS/close-waiting.json`, and then the command
runs again in a new folder.

**The public files** need no code of the product. `CLOSE` has the names of the turns to leave out. `--without` leaves
out all turns with words of a record, here of two. `SECOND` also has two files with turns that waited, and these aren't
published. So the names of the three files stand in the command:

```sh
python -B -m reader.turns.public TURNS PUBLIC \
  SECOND/turns-train.jsonl SECOND/turns-choose.jsonl SECOND/turns-test.jsonl \
  --close CLOSE --without RECORD RECORD
```

For our files, `CLOSE` was the whole list of [December 31](#what-stays-private), and the two records are those that name
their author. On January 1, 2027, this command made the four files with [these hashes](#digests). The list and the two
numbers stay private. For a list of your own, compare the finished turns with your questions:

```sh
cat SECOND/turns-train.jsonl SECOND/turns-choose.jsonl SECOND/turns-test.jsonl > ALL
python -B -m reader.turns.near ALL QUESTIONS > CLOSE
```

This doesn't compare what a visitor wrote before, as the check for our list did.
