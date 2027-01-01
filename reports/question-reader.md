# Can a small model read messages as well as a large one?

**Report of January 1, 2027, for [Issue #52](https://github.com/ThreeMonth03/depositarAI-research/issues/52).**
depositar AI asks a language model what each message to its search means. At the time of this study, this was gpt-oss
20B. We trained a smaller model, Nemotron 3.5 Bolt E4B, for this one request, and compared both.

**In short:** it passed the product's own test. It read 93 of 108 messages and 143 of 204 recorded plans right, gpt-oss
20B 85 and 142. This lead may be chance. It fits on one card with 11 GB,
and its median latency was 0.57 seconds in this test, against 3.1. Two AI judges then read its replies in
[30 invented visits](#decision), too. The model is public since January 1, 2027.

## Rules

All rules were written before the step that they are about, with one exception. All but the last were public in the
Issue by then.

| Date | Rule |
| --- | --- |
| December 29 | Two learning rates on the choosing turns. The better one gets two more seeds, and the middle one of the three goes on. It has to repair at least three more turns than it breaks, and add no more conditions wrongly than Bolt without training |
| December 30, before the first training | The way back to one file with 4 bits may cost at most four right turns |
| December 30, **after two scores** | If two runs have the same number right, the one with fewer conditions wrongly added goes on, then the smaller seed |
| December 30, after the first training | The product asks more now. So a second training follows, with the same settings and rules |
| December 31, after the second training | The product plans one more request. So a third training follows, with new kinds of messages and a second test |
| January 1, 2027 | The product doesn't take this request over. So the third training is dropped. Its three runs finished, and nobody scored them |
| January 1, 2027, before the run | One more test with 30 invented visits can still refuse the model. [Its rules](#decision) |

**The product's own test** runs once for each file. It passes with at least as many right decisions and right plans as
gpt-oss 20B on the same version, no more conditions wrongly added, and no more seconds.

## Data and runs

A program planned each message with its right answer. Gemma 4 26B wrote it, the code of the product checked it, and
gpt-oss 20B had to understand the same. The [data card](../reader/DATA_CARD.md) has all numbers.

| Training | Version of the product | Training turns | Choosing turns | Runs |
| --- | --- | ---: | ---: | --- |
| First | `c09c458f` | 543 | 74 | Rate 1e-4 with seed 1, rate 3e-5 with seeds 1 to 3 |
| Second | `aebd29ee` | 579 | 73 | Rate 3e-5 with seeds 1 to 3 |

Each run made two passes over the data with LoRA on one GTX 1080 Ti. The [model card](../reader/MODEL_CARD.md) has the
settings, the scores of each run and the checksums of the files.

## Results

**On the choosing turns,** made in the same way as the training:

| Training | Bolt without training | Trained | Lead with its 95% range |
| --- | ---: | ---: | ---: |
| First, seed 1 | 56 of 74 | 67 | +11 [4, 18] |
| Second, seed 3 | 56 of 73 | 62 | +6 [−1, 13] |

**On the product's own test,** which is private:

| | gpt-oss 20B | Bolt without training | Second training |
| --- | ---: | ---: | ---: |
| Right decisions, of 108 | 85 | 87 | **93** |
| Right plans, of 204 | 142 | 134 | **143** |
| Conditions wrongly added | 1 | 6 | 0 |
| Conditions lost | 1 | 2 | 0 |
| Median seconds | 3.1 | 0.67 | 0.57 |

**The second training against gpt-oss,** message by message:

| | Only the trained model is right | Only gpt-oss is right | Lead with its 95% range | Chance of a difference this large |
| --- | ---: | ---: | ---: | ---: |
| Decisions | 14 | 6 | +8 [−1, 17] | 12% |
| Plans | 17 | 16 | +1 [−10, 12] | 100% |

The first training has no test on the product, because the request had changed before.

## What this can't show

- **How real visitors would fare.** One model wrote all training messages, and no person has checked them.
- **Small differences.** 108 decisions and 204 plans show only large ones.
- **Messages with a filter in force.** The second training was made for them, and it gained nothing there: 24 of 33
  right on the choosing turns, and 25 without training.
- **Rare questions,** such as a count or a return to an earlier search. The training has 6 to 9 of each kind.
- **That another recipe would be worse.** We compared two learning rates and nothing else.

## Decision

**The second training may go on the site of the product.** The site plans this for early January 2027. It then makes the
plan of each search. gpt-oss 20B keeps all other work, such as the question which list a message means.

**One more test could still refuse it.** Its rules were written before the run, but they weren't public then. AI models
invented 30 visits with 139 messages. Nobody who trained the model had seen them, and they stay private. Each visit ran
twice on a copy of the product, with gpt-oss and with the small model. Two AI judges, Claude and Codex, then read every
reply without knowing which model was behind it. One of these would have refused the small model:

- It helped less often: both judges find at least 6 fewer messages that helped, or one judge at least 10 fewer.
- More than 4 additional searches, of 67, lost a filter or got a wrong one. Both judges have to say so.
- A message fails that didn't fail with gpt-oss, or the small model sends a reply that can't be used.

**None of them happened** on January 1, 2027:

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

## What is public

- The [model with its page](https://huggingface.co/threemonth03/depositarai-question-reader-nemotron-3.5-bolt-e4b), as
  version 1
- [615 of the 723 turns](https://github.com/ThreeMonth03/depositarAI-research/releases/tag/question-reader-turns-v1),
  with the credits of their records
- The [model card](../reader/MODEL_CARD.md), the [data card](../reader/DATA_CARD.md) and all programs

Private are the tests, the visits, and the turns that the data card counts.
