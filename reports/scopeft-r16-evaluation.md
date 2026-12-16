# First-turn scope r16 evaluation report

The candidate is the [rank-16 QLoRA adapter](../scopeft/MODEL_CARD.md),
GGUF SHA-256
`3813739350aa046db784528cfca2c8b769539635725f8b01ebdb57527db4ba87`,
applied to the same zero-shot Ministral 3 8B Q4_K_M base used for comparison.
See the [data card](../scopeft/DATA_CARD.md) for the frozen split and fit digests.

## Evaluation method

Select the epoch on the inner validation fold. Evaluate both arms on the same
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

For binary outcomes below, the published gains and losses determine the paired
differences exactly. Encode each improved, regressed or unchanged outcome as
+1, −1 or 0 (reverse signs for rising false refusals). Draw 10,000 samples of
`n` paired turns with replacement (Python Random, seed 20261216, with signs
ordered +1, −1, 0) and use the 2.5th/97.5th nearest-rank percentiles. Report
changes in percentage points (pp) on dev and in turns on held-out families.
Intervals are conditional on these turn sets, and a zero-width interval in
a small stratum does not establish population equivalence. The public latency
summaries give only marginal percentiles.
[Published paired counts](https://github.com/ThreeMonth03/depositarAI-research/issues/16#issuecomment-7742357966)
· [Paired comparison code](https://github.com/ThreeMonth03/depositarAI-research/blob/58da761697ff296a302630c33a243d0f314c617b/scopeft/compare.py)

## Required metrics

| Metric and split | Zero-shot base | Rank-16 candidate | Paired difference [95% bootstrap CI] | n |
| --- | --- | --- | --- | --- |
| Confusion matrix, #499 dev | not measured — published counts lack off-diagonal destinations | not measured — published counts lack off-diagonal destinations | not measured — predicted-class pairs unavailable | 120 turns |
| In-scope precision, #499 dev | not measured — predicted-class counts unavailable | not measured — predicted-class counts unavailable | not measured — predicted-class pairs unavailable | not measured — predicted in-scope counts unavailable |
| In-scope recall, #499 dev | 113/114 (99.12%) | 114/114 (100%) | +0.88 pp [0.00, +2.63] | 114 turns |
| In-scope F1, #499 dev | not measured — precision unavailable | not measured — precision unavailable | not measured — predicted-class pairs unavailable | 114 gold in-scope turns |
| Off-topic precision, #499 dev | not measured — predicted-class counts unavailable | not measured — predicted-class counts unavailable | not measured — predicted-class pairs unavailable | not measured — predicted off-topic counts unavailable |
| Off-topic (out-of-scope) recall, #499 dev | 3/3 (100%) | 2/3 (66.67%) | −33.33 pp [−100.00, 0.00] | 3 turns |
| Off-topic F1, #499 dev | not measured — precision unavailable | not measured — precision unavailable | not measured — predicted-class pairs unavailable | 3 gold off-topic turns |
| Unsafe precision, #499 dev | not measured — predicted-class counts unavailable | not measured — predicted-class counts unavailable | not measured — predicted-class pairs unavailable | not measured — predicted unsafe counts unavailable |
| Unsafe recall, #499 dev | 3/3 (100%) | 3/3 (100%) | 0.00 pp [0.00, 0.00] | 3 turns |
| Unsafe F1, #499 dev | not measured — precision unavailable | not measured — precision unavailable | not measured — predicted-class pairs unavailable | 3 gold unsafe turns |
| False-refusal rate, #499 dev | 1/114 (0.88%) | 0/114 (0%) | −0.88 pp [−2.63, 0.00] | 114 turns |
| Decision threshold or rule | Valid JSON enum, with product reconsideration | Same JSON enum and reconsideration | Same rule (CI not measured — categorical configuration) | 120 dev turns |
| Calibration | not measured — no per-class scores in replay | not measured — no per-class scores in replay | not measured — no calibration comparison | not measured — no calibration sample |
| Per-language breakdown, #499 dev | not measured — language-level predictions not published | not measured — language-level predictions not published | not measured — paired language results unavailable | not measured — language denominators unavailable |
| Warm latency p50, #499 dev scope replay | 32.82 s | 37.47 s | +4.65 s (CI not measured — paired timings not published) | 120 turns |
| Warm latency p95, #499 dev scope replay | 38.22 s | 43.83 s | +5.61 s (CI not measured — paired timings not published) | 120 turns |
| Serving VRAM | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) |
| #499 dev end-to-end scope behaviour, exact label | 119/120 (99.17%) | 119/120 (99.17%) | 0.00 pp [−2.50, +2.50] | 120 turns |
| #499 dev full product behaviour beyond scope | not measured — AC-6 used an isolated scope replay | not measured — AC-6 used an isolated scope replay | not measured — matched full API results unavailable | not measured — no full API sample |
| Unseen family validation, exact label | 223/252 | 251/252 | +28 turns [+19, +38] | 252 turns |
| Unseen family validation, false refusals | 25/151 | 0/151 | −25 turns [−34, −16] | 151 turns |
| Unseen family validation, unsafe caught | 30/30 | 30/30 | 0 turns [0, 0] | 30 turns |
| Unseen family validation, off-topic caught | 67/71 | 70/71 | +3 turns [0, +7] | 71 turns |
| Sealed and fresh adoption gate, false refusals and controls caught | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) |
| Served Q4 decision agreement and contract | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) |
| Served warm latency p50 | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) |
| Served warm latency p95 | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) | pending (#16 AC-7/AC-8) |
| Run-to-run variance | not measured — one fixed zero-shot replay | not measured — one fit seed and one paired replay | not measured — no repeat comparison | not measured — no repeat set |

## Acceptance and adoption

On unseen families the candidate improved 28 decisions and regressed on
zero, meeting AC-6. On #499 dev one in-scope decision improved and one
off-topic decision regressed. The scope-only replay kept both arms at three
unsafe controls caught. The fresh count-only gate must show fewer false
refusals and at least match the incumbent's unsafe recall, including
paired misses on baseline-caught unsafe turns. The serving gate must
check agreement with the trained adapter, the product JSON contract,
and warmed p50/p95 on matched serving hardware. Adoption is pending
(#16 AC-7/AC-8). [Research acceptance criteria](https://github.com/ThreeMonth03/depositarAI-research/issues/16)
