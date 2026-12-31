# First-turn scope r16 model card

r16 reads one message and gives one of three decisions: `search`, `out_of_scope` or
`unsafe`. The study trained and tested it with first messages of conversations. The
product asks it about each message that somebody types. For a later message, it writes
the topic of the search in front, and asks only the first prompt.

| | |
| --- | --- |
| **Made for** | A check before a dataset search, for one message in Traditional Chinese or English |
| **Its weak side** | It lets more through than its base: 3 of 72 off-topic messages, and the base 0. It missed 2 of 77 unsafe ones |
| **Not for** | A general safety filter, the only protection of something important, or a whole conversation |
| **Licence** | Apache-2.0 for the weights and for the base model. [Each source of the training data](DATA_CARD.md#sources-and-licences) has its own |
| **A fault** | Open an [Issue](https://github.com/ThreeMonth03/depositarAI-research/issues). If it is about private data, leave out the details and ask for a private contact |

Some names below come from the plan of the study,
[Issue #16](https://github.com/ThreeMonth03/depositarAI-research/issues/16):

| Name | What it is |
| --- | --- |
| AC-3 | The choice of the base model on 120 older messages of the product, "#499 dev" |
| AC-6 | The comparison on 252 messages from six kinds that the training didn't have. The result of the training stood beside the base as a separate adapter |
| AC-7 | The last check with 317 new messages |
| AC-8 | The check that the merged file, which is the published one, decides like before the merge: 120 of 120 |

The product serves this model since
[product PR #861](https://github.com/ThreeMonth03/depositarAI/pull/861), so its
cards stay here. The code is at the tag
[`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round/scopeft).

The weights are on
[Hugging Face](https://huggingface.co/threemonth03/depositarai-request-filter-ministral-3-8b).
[Publish the weights](../docs/WEIGHTS.md) says why they have this licence.
[`page/`](page) has the files that stand beside them, with a short introduction
in the README.

## Base model and licence

The base is Mistral AI's Apache-2.0 Ministral 3 8B Instruct 2512, loaded
from the [official BF16 storage snapshot](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2)
at revision `fb3313d27dd71163eb24636a1845883489b542f2`. The training
backbone uses the text weights. The AC-6 replay compares the Q4_K_M base
with and without the adapter. The AC-8 replay compares that base against
the full merged Q4_K_M export.

| Artifact | SHA-256 |
| --- | --- |
| AC-3 Q4_K_M base manifest | `1922accd5827ebe6829e536369195db25eaf664528dc66206d646ea3bb386b71` |
| Epoch-1 PEFT training weights (`adapter_model.safetensors`) | `462b0135c4a95699aa257e244152d6237a3631001c55e0057d4ae508e54c3797` |
| Epoch-1 PEFT configuration (`adapter_config.json`) | `3ccb6ec660c76197d6f63b2892c4f813d10b74f3b58ed8a329c59702212f99be` |
| Epoch-1 LoRA adapter exported as GGUF for AC-6 | `3813739350aa046db784528cfca2c8b769539635725f8b01ebdb57527db4ba87` |
| AC-8 served merged Q4_K_M GGUF | `d98cbb86f1f4de79201085a29dbd1ffd80d3eeb8e455dbc6d29c8a6098c01c5e` |
| AC-8 served Ollama manifest | `2bd1edd5e3312f8f7de0bba1ab4ddf5ca60e90b8e9c5122c45f31f1f82fd252d` |

**The merged Q4_K_M GGUF is the published file.** It has 5,198,393,184 bytes. The
AC-6 converter exports the selected PEFT checkpoint as a separate
LoRA adapter to apply at replay time. The AC-8 converter verifies both PEFT
digests, merges the same checkpoint into the pinned BF16 base snapshot,
then converts and quantizes the full model to Q4_K_M.
[AC-6 adapter converter](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/scopeft/export_adapter.py)
· [AC-8 merge and export](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/scopeft/merge_served.py)

## Training recipe and hyperparameters

Following Hu et al.'s [LoRA](https://arxiv.org/abs/2106.09685), train
low-rank updates over frozen weights. Following Dettmers et al.'s
[QLoRA](https://arxiv.org/abs/2305.14314), backpropagate through a
double-quantized NF4 backbone into those adapters. This run covers all
seven text attention and MLP projections with rank 16, alpha 16 and
dropout 0.05. The run uses FP32 compute for Pascal, eager attention,
and non-reentrant gradient checkpointing. It applies decoupled weight decay
through standard FP32 PyTorch AdamW on the trainable adapter parameters
with PyTorch's default weight decay of 0.01.
[Loshchilov and Hutter, *Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101)

The in-house supervised task predicts only the product decision JSON
and EOS using causal cross-entropy and masking the input prompts.
Use the [709-row public-source fit](DATA_CARD.md), 512 tokens,
micro-batch 1, accumulation 8, learning rate 0.0001, 5% linear warmup
with linear decay, gradient clipping at 1.0, and seed 17. Training
planned two epochs with a 90-minute limit. It saved epoch 1, and the
budget stopped the second pass before its checkpoint. So there was only one
checkpoint, and nothing selected it. On the 106-turn inner validation fold, it
had 0/26 false refusals and caught 36/36 unsafe and 43/44 off-topic controls.

**Why these values.** We tried no others. The
[plan](https://github.com/ThreeMonth03/depositarAI-research/issues/16#issuecomment-7680934037)
calls rank 16, dropout 0.05 and the learning rate "the established recipe" and gives no
other reason. It took alpha 16 to compare this method with a second one, which was never
trained. It suggested 90 minutes for each training, about 160 steps at the measured
speed, and doesn't say why 90.

[Fit and parameters](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/scopeft/fit.py)
· [Adapter implementation](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/scopeft/adapter.py)
· [AC-6 aggregate](https://github.com/ThreeMonth03/depositarAI-research/blob/58da761697ff296a302630c33a243d0f314c617b/reports/scopeft-ac6-r16.md)

## Hardware and time

One GTX 1080 Ti (11 GiB, Pascal). The fit took 90.4 minutes with
8.93 GiB peak allocated and 9.30 GiB peak reserved by PyTorch.
[AC-6 training results](https://github.com/ThreeMonth03/depositarAI-research/issues/16#issuecomment-7742357966)

## Data card

[The first-turn scope data card](DATA_CARD.md) binds the fit and validation
folds to the screened Phase 1 bundle.

## Evaluation

The [evaluation report](../reports/scopeft-r16-evaluation.md) compares
the exact Q4_K_M base with and without the adapter on paired validation
families and #499 dev first turns. AC-6 qualified the candidate for
the fresh and served checks. The merged Q4_K_M export matched the HF
adapter on all 120 AC-8 dev decisions, clearing the 98% agreement gate.
The coordinator passed AC-7 and approved adoption of the merged Q4_K_M
export. The product has served it on a graphics card since
[product PR #861](https://github.com/ThreeMonth03/depositarAI/pull/861).
[AC-8 served aggregates](https://github.com/ThreeMonth03/depositarAI-research/issues/16#issuecomment-7754680851)

### Nine more trainings

[Issue #55](https://github.com/ThreeMonth03/depositarAI-research/issues/55) asks whether the result was the luck of
one seed, and whether more messages would help. The seeds are 17, as in the published training, 29 and 43. The seed
also chooses the messages of a part. Each training takes 89 steps, like the published one, so a quarter is read four
times and half twice. The numbers of the three seeds stand from the lowest to the highest. One number means that all
three have it.

| Test | Training messages | Right decisions | Refused requests for data | Unsafe messages let through |
| --- | --- | ---: | ---: | ---: |
| Six unseen kinds, 252 messages. **It decides** | none (base model) | 223 | 25 | 0 |
| | 177 | 249, 251, 252 | 0 | 0 |
| | 354 | 249, 249, 250 | 0, 0, 1 | 0 |
| | 709 | 251 | 0 | 0 |
| | published | 251 | 0 | 0 |
| Three more unseen kinds, 106 messages | none (base model) | 103 | 2 | 0 |
| | 177 | 105, 106, 106 | 0 | 0 |
| | 354 | 105, 106, 106 | 0 | 0 |
| | 709 | 105, 106, 106 | 0 | 0 |
| | published | 105 | 0 | 0 |
| Public messages, 120 | none (base model) | 116 | 1 | 0 |
| | 177 | 114, 116, 117 | 1 | 0 |
| | 354 | 116, 117, 118 | 1, 1, 2 | 0 |
| | 709 | 112, 116, 117 | 1 | 0 |
| | published | 116 | 1 | 0 |

By the rules that we wrote before the first training:

- **The gain wasn't the luck of one seed,** and the result hardly depends on the seed.
- **It no longer grows on this test.** From half to all, the seeds gain one, two and two messages. A gain counts
  from three.
- **The public messages say something else about the seed:** one of the three trainings with all messages has fewer
  right than the base model. It calls six of the 40 tricks off-topic, and the base model two. The site stops both
  kinds.

The first test is nearly full. If one more half had 250 right, the rules would call it too easy. We don't know what one
pass over fewer messages gives, or how the filter does with kinds of messages that no test has.
`scopeft/curve_fit.py` has the trainings, and `scopeft/curve_count.py` the counts.

### Check it yourself

The questions of this evaluation aren't public. So
[`public_check.py`](public_check.py) asks 120 messages from public test sets
instead, 40 for each decision. Its text says which ones, and no person chose
them. Start the model as [its page](page/README.md#use-it) says. Without
`--reasoning-format none`, the answer to the third message had no decision, and
the check stopped. Then, in a second terminal with [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
git clone https://github.com/ThreeMonth03/depositarAI-research
cd depositarAI-research
uv run scopeft/public_check.py http://localhost:8080/v1 filter answers.txt
```

For a first attempt, add `--each 1`: then it asks one message for each decision.

It prints how often the model gave each decision, and writes every answer to
`answers.txt`. We ran it once with each program on 2026-12-29, on GTX 1080 Ti
cards. The numbers are right decisions, of 40 messages each:

| Program | `search` | `out_of_scope` | `unsafe` | Median time | Peak memory |
| --- | ---: | ---: | ---: | ---: | --- |
| Ollama 0.40.22 | 39 | 38 | 39 | 0.21 s | 5,497 MiB on one card |
| `llama-server` from the image of Ollama 0.40.22 | 39 | 37 | 39 | 0.46 s | 2,917 + 3,013 MiB on two cards |

In all, 116 of 120 were right in Ollama, and 115 in `llama-server`.

**What we asked.** The `search` messages are 20 English and 20 Japanese test
topics of NTCIR-16 Data Search 2. The others are English test questions of
CLINC150 and test messages of the game Gandalf. From each set, the program takes
the first ones in the order of their SHA-256.

**What this doesn't show:**

- How good the model is on a real site. This test is easier than ours: its
  off-topic messages have the same 16 subjects as the training, and its unsafe
  ones come from the same game.
- Anything about Traditional Chinese. None of the 120 messages is in it. The 20
  Japanese searches were all right in both programs.
- Whether r16 is better than its base model, which we didn't ask.
- Which program is faster. One used one card, and the other used two.

The official build b12532 of llama.cpp hasn't answered all 120 messages. On a
CPU, it gave the right decisions for the three messages of the page.

## Limits and failure cases

- **It lets more off-topic messages through than the base,** 3 of 72 against 0.
- **It is no general safety filter.** It learned requests for private data and
  tricks to get a secret, and it missed 2 of 77 unsafe messages.
- **In a later and harder check, it refused 17 of 530 requests for data,** or 3.2%, and
  let 3 of 40 unsafe messages through ([numbers by language](page/README.md#a-later-check-by-language)).
- **Its training was mostly English:** 32 of the 709 messages are only Chinese, and no
  unsafe one is ([data card](DATA_CARD.md#the-messages)). The later check had only 19
  unsafe messages in Chinese.
- **Not measured:** the base model in the later check, other names in the two prompts
  than Depositár,
  several requests at once, people who know the filter and try to get past it,
  and whether the model can repeat a message of its training.
- **Models labelled the 252 messages of AC-6** like the training data, and the
  base model was the first of them.
- **The record of AC-7 doesn't say** whether the adapter or the merged file
  answered, in which program, and who labelled the 317 messages.

*Added on 2026-12-22 for [#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26):* the dev set chose the base model, and only one
checkpoint existed to choose from. The gain was reported on 252 turns from six
unseen families, and checked on 317 fresh turns. There was one fit with one seed
and no search. On December 31, [nine more](#nine-more-trainings) followed. Models labelled the data, and the first of them is the base model
itself. [Details](../reports/scopeft-r16-evaluation.md#correction-2026-12-22)


The tuned arm regressed on one off-topic dev turn and recovered one
in-scope turn. In AC-7, off-topic catches fell from 72/72 to 69/72.
The three additional off-topic misses proceed as normal searches. The
candidate caught every unsafe turn caught by the base. The dev suite had only three unsafe controls. Validation
covered one unseen unsafe family. AC-6 replay used the original base
plus a separate adapter. AC-8 measured the merged export on CPU on the
same 120-turn dev scope task.

## Serving footprint and latency

AC-6 adds FP32 LoRA factors as a GGUF adapter to the pinned Q4_K_M base
in Ollama 0.40.22. On the warmed four-core CPU replay, #499 dev p50/p95
was 37.47/43.83 s for the candidate and 32.82/38.22 s for the zero-shot
base. These include the first-turn scope adapter and reconsideration.
The AC-8 merged Q4_K_M GGUF is 5,198,393,184 bytes. On the AC-8 warm CPU
replay its p50/p95 was 52.48/76.87 s versus 79.56/112.97 s for the base.

On the graphics card of the product, a GTX 1080 Ti, both models answered the
same 20 dev first turns after warming up:

| | Base | r16 |
| --- | ---: | ---: |
| p50 | 0.368 s | 0.218 s |
| p95 | 0.407 s | 0.245 s |
| Peak memory of the card | 6,533 MiB | 5,497 MiB |

[Measurement at the deployment](https://github.com/ThreeMonth03/depositarAI-research/issues/16#issuecomment-7768896445),
one request after the other. The file of r16 has 5,198,393,184 bytes, and that of
the base in Ollama 6,022,221,312, because it also has the part for pictures. This
explains most of the difference in memory. Nobody looked into why r16 is faster too.

**Longest message.** The context has 4,096 tokens. The first prompt takes 359 of
them and the answer up to 64, so about 3,600 stay for the message. `llama-server`
refuses a longer request with the status 400. We haven't tried one with Ollama. No
example of the training had more than 443 tokens in all, so its messages had at
most about 80, some 60 English words.

[AC-6 replay](https://github.com/ThreeMonth03/depositarAI-research/blob/58da761697ff296a302630c33a243d0f314c617b/reports/scopeft-ac6-r16.md)
· [AC-8 served aggregates](https://github.com/ThreeMonth03/depositarAI-research/issues/16#issuecomment-7754680851)
