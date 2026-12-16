# Model card

Use one card per checkpoint. This structure adopts the model details,
evaluation and limitations fields from Mitchell et al.'s
[Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993).

## Base model and licence

Record the publisher, exact base revision or digest, licence and candidate
checkpoint SHA-256. Include each serving export's SHA-256 and its relationship
to the training checkpoint.

## Training recipe and hyperparameters

Record trainable components, objective, optimizer, schedule, batches,
precision, sequence limits, seed, run length and checkpoint selection.
Link pinned source and configuration. Cite a paper only for methods actually
followed. State what changed and why. Describe the in-house steps.

## Hardware and time

Record training hardware, numerical precision, peak memory and elapsed time.

## Data card

Link the data card for the exact training input.

## Evaluation

Link the evaluation report with the
[required metric table](../../CONTRIBUTING.md#proposing-a-trained-model-for-adoption).
Identify the comparator, splits, scoring and pairing, the selection rule and
current acceptance status.

## Limits and failure cases

Describe the aggregate failure patterns and coverage or transfer limits
supported by the evaluation.

## Serving footprint and latency

Name the runtime and quantization, hardware, model size, serving memory and
latency p50 and p95. Link to matching measurements or state why they are
unavailable.
