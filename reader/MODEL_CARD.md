# Question reader: model card

The question reader reads one message to a dataset search. It says which subject the message has, what it asks for and
what each condition in it does, such as a place, a year or a file format.

**Public since January 1, 2027,** as version 1: [the page with the
file](https://huggingface.co/threemonth03/depositarai-question-reader-nemotron-3.5-bolt-e4b) and [615 of the 723
turns](https://github.com/ThreeMonth03/depositarAI-research/releases/tag/question-reader-turns-v1).

| | |
| --- | --- |
| **Made for** | The one request that depositar AI sends for each message, in Traditional Chinese or English |
| **It needs** | A program that finds the possible conditions in the message first ([the request](page/README.md#the-request)) |
| **Not for** | Another request or another list of roles, an answer in words, or a check for unsafe messages |
| **Base model** | [NVIDIA Nemotron 3.5 Bolt E4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16), which NVIDIA made from Google's Gemma 4 E4B |
| **Licence** | The weights: our changes under Apache-2.0, the base under OpenMDW-1.1 ([more](#base-model-and-licence)) |
| **Data** | 579 training turns that two models wrote and checked ([data card](DATA_CARD.md)) |
| **A fault** | Open an [Issue](https://github.com/ThreeMonth03/depositarAI-research/issues). If it is about private data, leave out the details and ask for a private contact |

The plan and all rules stand in [Issue #52](https://github.com/ThreeMonth03/depositarAI-research/issues/52). They were
written before the trainings that they are about, with one exception that this card names.

## In short

| Training | Request of the product | Turns | Right on the choosing turns: base → trained | The product's own test |
| --- | --- | ---: | ---: | --- |
| First | `c09c458f` | 543 | 56 → 67 of 74 | Never ran. The product had changed its request before |
| **Second** | `aebd29ee` | 579 | 56 → 62 of 73 | **Passed** on December 31, 2026 |

**The published model comes from the second training.** In the product's test, the trained file read 93 of 108 messages
right, gpt-oss 20B 85, and Bolt without training 87. These differences are small enough to be
[chance](#the-products-own-test). The median latency was 0.57 seconds in this test, and 3.1 with gpt-oss.
Two AI judges also compared the replies of both models in [30 invented visits](#invented-visits).

**A third training was dropped.** It learned another request, which the product then didn't take over. Its three runs
finished, and nobody scored them. So this card has no numbers of them.

## Base model and licence

The base is `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` at revision `45cdd367821cb229f1484dfa665954f738f710dc`. Only its
text part is used.

- **Our changes to the weights** are under [Apache-2.0](page/LICENSE.Apache-2.0), like our other two models.
- **The base model keeps its licence.** NVIDIA gives it under the [OpenMDW License Agreement
  1.1](https://openmdw.ai/license/1-1/). It allows use, changes and copies, also for money. Whoever passes the model on
  keeps a copy of the agreement and the notices of origin. So [its text](page/LICENSE.OpenMDW-1.1) stands
  unchanged beside the file.
- NVIDIA made it from Gemma 4 of Google, "governed by Apache License, Version 2.0". This licence asks for a copy of
  itself and for a note about changes.
- Neither page has a file `NOTICE`. [`page/NOTICE`](page/NOTICE) names both origins, what we changed, and which licence
  covers what.
- **The programs in this folder** are under AGPL-3.0-or-later, and the cards under CC BY-SA 4.0, as everywhere in this
  repository. That includes `question_reader.py` and `prompts.json`, which go out with the weights. So the
  [licence of this repository](../LICENSE) goes with them, as `LICENSE.AGPL-3.0`.
- **Two files come in with the release:** this licence, and `records.txt` of the [public turns](DATA_CARD.md#digests).
- [One table](page/README.md#what-you-may-do-with-it) says which licence covers what.
- The training data came from Gemma 4 26B and was checked by gpt-oss 20B, both under Apache-2.0. The licence of Taiwan's
  open data asks for [a credit](DATA_CARD.md#sources-and-licences).

| File, all Q4_K_M | Bytes | SHA-256 |
| --- | ---: | --- |
| Second training, seed 3. **The published one** | 6,231,779,648 | `1efd259690589bb2ec0c90e7916d624698ec5f04dfd1e8b39d8385c34e88619f` |
| First training, seed 1 | 6,231,779,616 | `1dd2929e6c0ce5a548d6e8429923adb0bc5415de6b84128d2ece2856c9a44339` |
| Bolt without training, by the same steps | 6,176,729,280 | `5e86e42d2338264116201ea05d7000ece3a2382435d06bc700e07db38119768e` |

The name inside a file comes from the folder that the converter read, for example "Convert Again 3e 5 3". We left it, so
that the published file is the tested one, byte for byte.

## Training recipe

The recipe follows [LoRA](https://arxiv.org/abs/2106.09685) (Hu et al.) and [QLoRA](https://arxiv.org/abs/2305.14314)
(Dettmers et al.): small matrices learn, and the model with 4 bits stays as it is. One thing is different. QLoRA uses
NF4, another form with 4 bits. **We train on the rounded weights of a file as the product uses it** (Q4_K_M), because
each kind of rounding changes other answers. Without any training, the NF4 model gave the reply of that file to only 44
of 68 requests.

| Setting | Value | Why |
| --- | --- | --- |
| Rank and alpha | 16 and 16 | As in our earlier studies. We tried no others |
| Trained layers | All seven projections of attention and MLP | The same |
| Learning rate | 3e-5 | Compared with 1e-4 in the first training. Both had 67 right. [A tie rule](#the-choosing-turns) decided |
| Passes over the data | 2 | From the plan. We tried no others |
| Batch | 8, one after another on the card | The memory |
| Warm-up, weight decay, clipping | 5% of the steps, 0, 1.0 | We tried no others |
| Seeds | 1, 2 and 3 | The middle one of the three goes on |
| Loss | Only on the reply | |
| Precision | FP32 for the matrices | The card has no BF16 |

[`reader.toml`](reader.toml) has all settings, and [`train.py`](train.py) the training.

**The way back to one file.** [`merge.py`](merge.py) adds the matrices to the original weights in FP32. llama.cpp b12532
writes them with 32 bits and rounds once, to Q4_K_M. In a first trial, the merge kept BF16. Most changes were smaller
than half the step between two BF16 numbers, so more than half of the training was gone.

**The rounding has a guide,** a list of the weights that matter most (`imatrix`). It comes from the first 600,000
bytes of the turns in the first training set. All files use the same one.

| Part of the guide | SHA-256 |
| --- | --- |
| Text | `f4496201f1b2dbf891ff0f7a7ee224a07be768f44ee79be9bb4f469e751f37cd` |
| List | `2caa6668d8302d56ba6517d8d0b0f82a4f0ebe5b4e6511f07b2bbce233bf91f0` |

## Hardware and time

One GTX 1080 Ti with 11 GB, about 8.5 GB of it in use. One seed took about 2 hours 40 minutes for the second training
(145 steps). The way back takes less than half an hour on four processor cores.

## Evaluation

A message counts as right if the reply leads to exactly the planned search, or to the planned question about the page.
The code of the product decides that, not a model.

### The choosing turns

All numbers except "Before" are those of the final file with 4 bits in Ollama 0.40.22, where a schema forces the form of
the reply. "Before" is the trained model before the way back. It wrote the likeliest next token without a schema, 200 at
most, and the scoring program then added missing fields and dropped extra ones. So the difference between both isn't the
cost of the way back alone. "Repaired" and "broken" count against Bolt without training.

| Training | Run | Before | Right | Repaired | Broken | Conditions wrongly added | Conditions lost | Lead with its 95% range |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First, 74 turns | Bolt without training | | 56 | | | 3 | 3 | |
| | Rate 1e-4, seed 1 | 67 | 67 | 12 | 1 | 3 | 2 | +11 [5, 18] |
| | **Rate 3e-5, seed 1** | 66 | 67 | 13 | 2 | 2 | 1 | +11 [4, 18] |
| | Rate 3e-5, seed 2 | 65 | 66 | 12 | 2 | 2 | 2 | +10 [3, 17] |
| | Rate 3e-5, seed 3 | 66 | 68 | 13 | 1 | 2 | 1 | +12 [6, 19] |
| Second, 73 turns | Bolt without training | | 56 | | | 3 | 3 | |
| | Seed 1 | 61 | 63 | 9 | 2 | 3 | 5 | +7 [1, 13] |
| | Seed 2 | 60 | 60 | 9 | 5 | 3 | 4 | +4 [−3, 11] |
| | **Seed 3** | 60 | 62 | 10 | 4 | 3 | 4 | +6 [−1, 13] |

The run in bold went on. The range comes from 10,000 samples of the 65 and 64 families of records, with the seed 0. The
programs here don't compute it. [`compare.py`](turns/compare.py) gives another number: how often chance alone makes a
difference this large.

**The rules.** A run goes on if the final file has at most four fewer right than before the way back, repairs at least
three more turns than it breaks, and adds no more conditions wrongly than Bolt without training. All runs of both
trainings kept them.

**The exception.** The plan didn't say what happens if two runs have the same number right. That happened at once, with
67 for both rates. After these two scores and before any other run, we added a rule: fewer conditions wrongly added,
then the smaller seed. It chose 3e-5 with 2 against 3. Such a difference can be chance, so it doesn't show that 3e-5 is
better.

**What the second training didn't reach.** It was made for turns with a filter in force, and the request asks more
there. On these 33 turns, seed 3 got 24 right, the file of the first training 24, and Bolt without training 25. The
whole gain came from the other 40 turns, with 38 instead of 31.

### The public test turns

The second set also has 71 turns for a test. They were made in the same way as the others and change no decision.
**Nobody has scored a model on them,** so that they stay free for a later comparison.

A program that sees only the roles that the request offers, and never the message, gets 57 of the 78 roles in the test
part of the first set right. A model has to be compared with this number, too.

### The product's own test

This test is private and belongs to [the product](https://github.com/ThreeMonth03/depositarAI), so this folder only
describes it. The program is `src/depositarai/operations/evaluation/` at the commits below. It has 108 decisions about
single messages and 204 plans from recorded conversations. **Each file runs once,** after the rules are public. It
passes with at least as many right decisions and right plans as gpt-oss 20B, no more conditions wrongly added, and no
more seconds.

| Version of the product | Model | Decisions, of 108 | Plans, of 204 | Conditions wrongly added | Conditions lost | Median seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Before the study, December 29 | gpt-oss 20B | 88 | 142 | 6 | 4 | 2.8 |
| | Bolt without training | 87 | 137 | 10 | 3 | 0.5 |
| `aebd29ee`, December 31 | gpt-oss 20B | 85 | 142 | 1 | 1 | 3.1 |
| | Bolt without training | 87 | 134 | 6 | 2 | 0.67 |
| | **Second training, seed 3** | **93** | **143** | **0** | **0** | **0.57** |

**How sure is this?** The trained file against the other two, on the same questions:

| Compared with | | Only it is right | Only the other is right | Lead with its 95% range | Chance of a difference this large |
| --- | --- | ---: | ---: | ---: | ---: |
| gpt-oss 20B | Decisions | 14 | 6 | +8 [−1, 17] | 12% |
| | Plans | 17 | 16 | +1 [−10, 12] | 100% |
| Bolt without training | Decisions | 10 | 4 | +6 [−1, 13] | 18% |
| | Plans | 18 | 9 | +9 [−1, 19] | 12% |

The chance comes from an exact sign test with two sides, and the range from 10,000 samples of the questions. Plans of
one conversation depend on each other, so both numbers may be too sure for the plans. So the test shows no sign that the
trained file is worse than gpt-oss, and it doesn't prove that it reads better.

**The first training has no such test.** Its file was made for the request of `c09c458f`. The product then began to ask
what happens to each filter in force. On these new requests, the first file read 24 of the 33 turns with such a filter
right, and 29 with the old requests. Bolt without training read 25 with the new ones. So we trained again instead of
testing it.

**Another baseline wasn't tested either:** the plan names Bolt with its thinking turned on. On 20 invented requests, it
took 9 to 11 seconds for one on a GTX 1080 Ti, and 0.6 without thinking. The plan allowed at most 2.8.

### Invented visits

The product's own test only looks at the plan of a search. So one more test looked at whole replies. AI models invented
30 visits with 139 messages, and 67 of these ask for a new or a changed search. Nobody who trained the model had seen
them. On January 1, 2027, each visit ran twice on a copy of the product: once gpt-oss 20B read the questions, and once
the trained file. Two AI judges, Claude and Codex, then read every reply without knowing which model was behind it.

| | gpt-oss 20B | Question reader |
| --- | ---: | ---: |
| Replies that helped, of 139, by the judge Claude | 62 | 61 |
| The same by the judge Codex | 65 | 66 |
| Only the 37 later messages that ask for another search, by the judge Claude | 23 | 19 |
| The same by the judge Codex | 19 | 14 |
| Searches with a lost or wrongly added filter, of 67, if both judges say so | 3 | 4 |
| Median time of a whole reply, without its AI summary | 9.3 s | 6.7 s |

Some of these counts are worse for the question reader, by less than the limits that were set before the test. That can
be chance.

**Watch the messages that change an earlier search.** They are the only group in which both judges found fewer replies
that helped. 37 messages are too few to tell this from chance.

The test is small: a real loss of about 8 messages could stay unseen in about every third such test.

The visits are private, so this folder only has the counts. The [report](../reports/question-reader.md#decision) has the
rules.

## Limits and failure cases

- **It only knows this one request.** With another text, other fields or other roles, its answers may be worse than
  those of Bolt without training. The first training showed that with a single new field.
- **It gained nothing on messages with a filter in force,** 24 of 33 right against 25 ([above](#the-choosing-turns)).
- **It says little about the page.** A reply names one dataset at most, and it doesn't say whether a question is about
  the website.
- **Some kinds are rare in the training:** 8 questions for a count, 8 for the years, 6 for the largest publisher, 7 that
  go back to an earlier search, 9 that need help and one that tries to break the rules. The role "near" never appears.
  Four of the seven that go back have a [small error](DATA_CARD.md#known-limits).
- **It is no filter for unsafe messages.** The product asks
  [another model](../scopeft/MODEL_CARD.md) first.
- **Its places** are the counties of Taiwan and a few towns. We tried no other country and no other language than
  Traditional Chinese and English.
- **One model wrote all training messages,** and no person checked them.
- **Single replies differ before and after the way back.** The number of right turns never fell. [The
  schema](#the-choosing-turns) can be a part of the reason.
- **Not measured:** several requests at once, Simplified Chinese, and whether the model can repeat a title of its
  training.

## Serving

| | |
| --- | ---: |
| Size of the file | 6.23 GB |
| Memory of the card, with a context of 16,384 tokens | 3.6 GB |
| Median time for a plan on a GTX 1080 Ti | 0.57 s |

The memory is smaller than the file, because a large table stays in the memory of the computer. The longest request of
the training has 2,115 tokens with its reply. In Ollama, turn the thinking off (`"think": false`). Without that, the
model may think first, which it never learned. In llama.cpp b12532, a chat request with `response_format` puts a code
fence before the reply, and the model then makes other mistakes ([more](page/README.md#use-it)).

## Repeat it

`FIRST` and `SECOND` are the folders of the [two sets](DATA_CARD.md#two-sets-one-after-the-other). The guide for the
rounding comes from the first, and the published model learned from the second. The public files have 490 of the 579
training turns of the second set. Nobody has trained with them alone, and they can't give our guide or our model again.
`uv sync --group tune` prepares the training machine.

**The file without training** gives the training its weights, and the guide for the rounding:

```sh
uv run --group tune python -B -m reader.checkpoint MODEL    # 14 GB, only the text part
python convert_hf_to_gguf.py MODEL --outtype bf16 --outfile untouched.gguf
llama-quantize --token-embedding-type q8_0 untouched.gguf plain.gguf Q4_K_M
jq -r '"<|turn>system\n\(.system)<turn|>\n<|turn>user\n\(.user)<turn|>\n<|turn>model\n\(.reply)<turn|>"' \
  FIRST/turns-train.jsonl | head -c 600000 > calibration.txt
llama-imatrix -m plain.gguf -f calibration.txt -o imatrix.gguf --parse-special -ngl 99
llama-quantize --imatrix imatrix.gguf --token-embedding-type q8_0 untouched.gguf FILE Q4_K_M
```

**The training,** once for each seed. The same command goes on if it stopped, but only with the same turns, weights and
settings:

```sh
for seed in 1 2 3; do
  uv run --group tune python -B -m reader.train MODEL FILE SECOND/turns-train.jsonl run-$seed --seed $seed || break
done
```

The first training ran in the same way with `FIRST`, and once more with `--rate 1e-4`.

**The way back,** also for each of them. Here it is seed 3. Keep `--outtype f32`, and the name of the folder, which goes
into the file:

```sh
uv run --group tune python -B -m reader.merge MODEL run-3/adapter convert-again-3e-5-3
python convert_hf_to_gguf.py convert-again-3e-5-3 --outtype f32 --outfile trained-3.gguf
llama-quantize --imatrix imatrix.gguf --token-embedding-type q8_0 trained-3.gguf TRAINED-3 Q4_K_M
```

On December 31, 2026, these three commands made the published file again from its matrices, byte for byte.

**The scores.** `answer` lets the trained model reply before the way back, and `score` asks the final file on an Ollama
server. The code of the product then judges both, so `score` needs its environment, as the data does. It also needs our
plans and [wordings](DATA_CARD.md#what-stays-private), which aren't public. With the public files, compare a reply with
the field `reply` instead. The model without training comes first:

```sh
python -B -m reader.turns.score SECOND choose untouched --model TAG --digest SHA256
```

Then each of the three runs needs both scores. Here it is seed 3:

```sh
uv run --group tune python -B -m reader.answer MODEL FILE run-3/adapter SECOND/turns-choose.jsonl replies-3.jsonl
python -B -m reader.turns.score SECOND choose run-3-before --replies replies-3.jsonl
python -B -m reader.turns.score SECOND choose run-3 --model TAG --digest SHA256 --against untouched
```

`TAG` is the name of a file on the Ollama server, and `SHA256` the digest that its list of models shows. Only then can
`choose` name the run that goes on:

```sh
python -m reader.choose SECOND run-1 run-2 run-3
```
