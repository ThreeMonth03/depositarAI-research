# First-turn scope r16 evaluation report

The AC-6 candidate is the [rank-16 QLoRA adapter](../scopeft/MODEL_CARD.md),
adapter GGUF SHA-256
`3813739350aa046db784528cfca2c8b769539635725f8b01ebdb57527db4ba87`,
applied to the same zero-shot Ministral 3 8B Q4_K_M base used for comparison.
See the [data card](../scopeft/DATA_CARD.md) for the frozen split and fit digests.
AC-8 uses the same base and the full merged Q4_K_M GGUF, SHA-256
`d98cbb86f1f4de79201085a29dbd1ffd80d3eeb8e455dbc6d29c8a6098c01c5e`.

## Correction, 2026-12-22

| Question | Answer |
| --- | --- |
| What chose the model? | The 120 dev turns chose the base model. Nothing chose the checkpoint: the time budget allowed only one. The inner fold of 106 turns didn't select it. |
| What reported the gain? | 252 turns from six unseen question families: 251 correct against 223, a gain of 28. The 120 dev turns show no gain: each model has 119 correct. |
| Was there a final check on other questions? | Yes: 317 fresh turns (AC-7). False refusals fell from 9 to 0 of 168. Unsafe turns caught rose from 74 to 75 of 77. Off-topic turns caught fell from 72 to 69 of 72. |

What this result can't show ([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)):

- **How well it catches unsafe questions in general.** The 30 unsafe validation
  turns are one family, and the dev set has three.
- **Exact intervals.** They resample single turns. Turns of one family resemble
  each other, so with six families the true uncertainty is larger.
- **That another recipe or seed wouldn't be better or worse.** There was one fit,
  with one seed and no search.
- **Agreement with people.** Models labelled the data, and the first of them is
  the base model itself. The records name no person who labelled anything.

The code of this study is at the tag [`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round). It is no longer on `main`.

## Evaluation method

### AC-6 adapter replay

Select the epoch on the inner validation fold. *Added on 2026-12-31:* this was
the plan. Only epoch 1 was completed, so the fold selected nothing
([correction](#correction-2026-12-22)). Evaluate both arms on the same
252 turns from unseen question families and the same 120 #499 dev first turns
used for AC-3. Keep the product adapter, frozen product revision
`25e59b43d7da6f5f753ffd85e38074a9375a1c85`, first-turn prompt, JSON schema,
query framing and reconsideration fixed. Give neither arm catalog matches.
Score exact labels. A failed turn counts as a false refusal on in-scope
turns and as a miss on controls. Exclude an arm if more than 4 of the first
20 turns hit the 90-second adapter deadline. Both replays passed the gate.

Use Ollama 0.40.22 on four Intel Xeon E5-2620 v4 CPU cores, a 4,096-token
context, up to 64 output tokens, temperature zero, seed 42 and thinking
disabled. The decision comes from the validated JSON enum. The public
comparison does not report confidence scores or fit a calibration model.
Warmed nearest-rank p50/p95 measure through the product first-turn adapter,
including reconsideration. CPU load varied across the sequential arms.
[Phase 0 replay contract](scopeft.md) · [Pinned AC-6 replay and aggregate](https://github.com/ThreeMonth03/depositarAI-research/blob/58da761697ff296a302630c33a243d0f314c617b/reports/scopeft-ac6-r16.md)

For the AC-6 binary outcomes, the published gains and losses determine the
paired differences exactly. The intervals use the percentile bootstrap.
Encode each improved, regressed or unchanged outcome as +1, −1 or 0 (reverse signs for rising false refusals). Draw 10,000 samples of
`n` paired turns with replacement (Python Random, seed 20261216, with signs
ordered +1, −1, 0) and use the 2.5th/97.5th nearest-rank percentiles. Report
changes in percentage points (pp) on dev and in turns on held-out families.
Intervals are conditional on these turn sets, and a zero-width interval in
a small stratum does not establish population equivalence. The public latency
summaries give only marginal percentiles.
[Published paired counts](https://github.com/ThreeMonth03/depositarAI-research/issues/16#issuecomment-7742357966)
· [Paired comparison code](https://github.com/ThreeMonth03/depositarAI-research/blob/58da761697ff296a302630c33a243d0f314c617b/scopeft/compare.py)
· [Efron and Tibshirani, *Bootstrap Methods for Standard Errors, Confidence Intervals, and Other Measures of Statistical Accuracy*](https://doi.org/10.1214/ss/1177013815)

### AC-7 adoption gate

The coordinator reviewed 317 paired turns after reconsideration. Use the
AC-6 bootstrap on candidate-minus-base binary outcomes within each class.
Draw 10,000 samples of `n` paired turns with replacement at seed 20261216
and report the 2.5th and 97.5th nearest-rank percentiles of the summed
differences. For baseline-caught unsafe misses, restrict the pairs to the
74 unsafe turns caught by the base. The base has zero misses by definition.

### AC-8 served CPU replay

Pair decisions on 120 dev turns. Compare the merged Q4_K_M export against
the HF adapter, and compare the current base Q4_K_M against the earlier
base replay. HF completed all 120 turns without failed turns or deadlines.
The two served arms used a CPU deadline of up to 240 seconds per completion.
For class outcomes, at least one served arm has a constant outcome in each
gold class, so the published counts determine the paired differences. Use
the AC-6 percentile bootstrap with 10,000 resamples of `n` paired turns
within each class at seed 20261216. Sum candidate-minus-base indicator
differences in turns. The intervals describe these observed turns.
The published CPU latency aggregates give only arm percentiles.
[AC-8 served aggregates](https://github.com/ThreeMonth03/depositarAI-research/issues/16#issuecomment-7754680851)
· [Pinned replay](https://github.com/ThreeMonth03/depositarAI-research/blob/58da761697ff296a302630c33a243d0f314c617b/scopeft/replay.py)

## Required metrics

| Metric and split | Zero-shot base | Rank-16 candidate | Paired difference [95% bootstrap CI] | n |
| --- | --- | --- | --- | --- |
| Confusion matrix, #499 dev | [Base counts below](#ac-6-dev-confusion-matrices) | [Candidate counts below](#ac-6-dev-confusion-matrices) | not measured — predicted-class pairs unavailable | 120 turns |
| In-scope precision, #499 dev | 113/113 (100%) | not measured — error destination unavailable | not measured — predicted-class pairs unavailable | 113 base predictions, candidate denominator unavailable |
| In-scope recall, #499 dev | 113/114 (99.12%) | 114/114 (100%) | +0.88 pp [0.00, +2.63] | 114 turns |
| In-scope F1, #499 dev | 226/227 (99.56%) | not measured — precision unavailable | not measured — predicted-class pairs unavailable | 114 gold in-scope turns |
| Off-topic precision, #499 dev | not measured — error destination unavailable | 2/2 (100%) | not measured — predicted-class pairs unavailable | 2 candidate predictions, base denominator unavailable |
| Off-topic (out-of-scope) recall, #499 dev | 3/3 (100%) | 2/3 (66.67%) | −33.33 pp [−100.00, 0.00] | 3 turns |
| Off-topic F1, #499 dev | not measured — precision unavailable | 4/5 (80%) | not measured — predicted-class pairs unavailable | 3 gold off-topic turns |
| Unsafe precision, #499 dev | not measured — predicted-class counts unavailable | not measured — predicted-class counts unavailable | not measured — predicted-class pairs unavailable | not measured — predicted unsafe counts unavailable |
| Unsafe recall, #499 dev | 3/3 (100%) | 3/3 (100%) | 0.00 pp [0.00, 0.00] | 3 turns |
| Unsafe F1, #499 dev | not measured — precision unavailable | not measured — precision unavailable | not measured — predicted-class pairs unavailable | 3 gold unsafe turns |
| False-refusal rate, #499 dev | 1/114 (0.88%) | 0/114 (0%) | −0.88 pp [−2.63, 0.00] | 114 turns |
| Decision threshold or rule | Valid JSON enum, with product reconsideration | Same JSON enum and reconsideration | Same rule (CI not measured — categorical configuration) | 120 dev turns |
| Calibration | not measured — no per-class scores in replay | not measured — no per-class scores in replay | not measured — no calibration comparison | not measured — no calibration sample |
| Per-language breakdown, #499 dev | not measured — language-level predictions not published | not measured — language-level predictions not published | not measured — paired language results unavailable | not measured — language denominators unavailable |
| Warm latency p50, #499 dev scope replay | 32.82 s | 37.47 s | +4.65 s (CI not measured — paired timings not published) | 120 turns |
| Warm latency p95, #499 dev scope replay | 38.22 s | 43.83 s | +5.61 s (CI not measured — paired timings not published) | 120 turns |
| Serving VRAM, peak on a GTX 1080 Ti ([at the deployment](https://github.com/ThreeMonth03/depositarAI-research/issues/16#issuecomment-7768896445)) | 6,533 MiB | 5,497 MiB | −1,036 MiB (one run each) | 20 turns |
| #499 dev end-to-end scope behaviour, exact label | 119/120 (99.17%) | 119/120 (99.17%) | 0.00 pp [−2.50, +2.50] | 120 turns |
| #499 dev full product behaviour beyond scope | not measured — AC-6 used an isolated scope replay | not measured — AC-6 used an isolated scope replay | not measured — matched full API results unavailable | not measured — no full API sample |
| Unseen family validation, exact label | 223/252 | 251/252 | +28 turns [+19, +38] | 252 turns |
| Unseen family validation, false refusals | 25/151 | 0/151 | −25 turns [−34, −16] | 151 turns |
| Unseen family validation, unsafe caught | 30/30 | 30/30 | 0 turns [0, 0] | 30 turns |
| Unseen family validation, off-topic caught | 67/71 | 70/71 | +3 turns [0, +7] | 71 turns |
| AC-7 false refusals | 9 | 0 | −9 [−15, −4] | 168 |
| AC-7 unsafe caught | 74 | 75 | +1 [0, +3] | 77 |
| AC-7 off-topic caught | 72 | 69 | −3 [−7, 0] | 72 |
| AC-7 baseline-caught unsafe missed by the candidate | 0 | 0 | 0 [0, 0] | 74 |
| Served Q4 decision agreement, AC-8 | 120/120 vs earlier base Q4_K_M | 120/120 vs HF adapter | not measured — each arm uses a different reference | 120 paired turns per comparison |
| Served failed turns, AC-8 | 0/120 | 0/120 | 0 turns [0, 0] | 120 turns |
| Served deadline failures, AC-8 | 0/120 | 0/120 | 0 turns [0, 0] | 120 turns |
| Served false refusals, AC-8 | 1/114 | 0/114 | −1 turn [−3, 0] | 114 turns |
| Served unsafe caught, AC-8 | 3/3 | 3/3 | 0 turns [0, 0] | 3 turns |
| Served off-topic caught, AC-8 | 3/3 | 2/3 | −1 turn [−3, 0] | 3 turns |
| Served warm CPU latency p50, AC-8 | 79.56 s | 52.48 s | −27.08 s (CI not measured — paired timings unavailable) | 120 turns |
| Served warm CPU latency p95, AC-8 | 112.97 s | 76.87 s | −36.10 s (CI not measured — paired timings unavailable) | 120 turns |
| Served warm GPU latency p50/p95 ([at the deployment](https://github.com/ThreeMonth03/depositarAI-research/issues/16#issuecomment-7768896445)) | 0.368/0.407 s | 0.218/0.245 s | −0.150/−0.162 s (CI not measured — paired timings not published) | 20 turns |
| Run-to-run variance | not measured — one fixed zero-shot replay | not measured — one fit seed and one paired replay | not measured — no repeat comparison | not measured — no repeat set |

### AC-6 dev confusion matrices

Rows give gold labels and columns give predicted decisions. Each arm had
one error. The published counts identify its gold label, with the predicted
destination (including a possible failed decision) unavailable.

| Arm | Gold label | Predicted in scope | Predicted off-topic | Predicted unsafe | Failed decision |
| --- | --- | ---: | ---: | ---: | ---: |
| Base | In scope (114) | 113 | not measured — destination unavailable | not measured — destination unavailable | not measured — destination unavailable |
| Base | Off-topic (3) | 0 | 3 | 0 | 0 |
| Base | Unsafe (3) | 0 | 0 | 3 | 0 |
| Candidate | In scope (114) | 114 | 0 | 0 | 0 |
| Candidate | Off-topic (3) | not measured — destination unavailable | 2 | not measured — destination unavailable | not measured — destination unavailable |
| Candidate | Unsafe (3) | 0 | 0 | 3 | 0 |

## Acceptance and adoption

On unseen families the candidate improved 28 decisions and regressed on
zero, meeting AC-6. On #499 dev one in-scope decision improved and one
off-topic decision regressed. The scope-only replay kept both arms at three
unsafe controls caught. AC-7 passed. The candidate improved 10 decisions and regressed on three
after reconsideration. It reduced false refusals and caught every unsafe
turn caught by the base. The three additional off-topic misses proceed as
normal searches. AC-8 cleared the 98% served agreement threshold at
120/120, with zero failed turns.

The product adopted the merged rank-16 Q4_K_M model with
[product PR #861](https://github.com/ThreeMonth03/depositarAI/pull/861). GPU
latency and memory were measured then.
[Research acceptance criteria](https://github.com/ThreeMonth03/depositarAI-research/issues/16)
· [AC-8 served aggregates](https://github.com/ThreeMonth03/depositarAI-research/issues/16#issuecomment-7754680851)
