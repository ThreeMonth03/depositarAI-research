# Reranker distillation

Issue #13 uses the frozen #10 training groups, its held-in split and its fixed
development pools. The licence ledger records the pinned teacher and candidate
backbones. Artifact identity and training parameters are in `rr13.toml`.
[Issue #13](https://github.com/ThreeMonth03/depositarAI-research/issues/13) ·
[Licence ledger](../reports/reranker-distillation-licences.md)

## Training

Use Python 3.12 or later, PyTorch 2.14.1+cu126, Transformers 4.55.4 and
Safetensors. Use the content-addressed model snapshots listed in the recipe.
The mmBERT snapshots publish PyTorch weights. The loader verifies the complete
snapshot before using the weights-only loader. Use the exact #10 groups,
manifest, dev and probe receipts, sealed count receipt, and final assembly
receipt together under the private data directory.

```sh
python -B -m reranker.distil_provenance --bundle "$DATA_DIR"
```

On the product host, the original dev command in `reranker/README.md` can
repeat the #10 screen against the original candidate file and catalog snapshot.
Compare its new receipt to the original using `--dev-recheck`. The original
probe and sealed summaries are tied to the immutable bundle by the receipts.
Any new groups require the open screens and coordinator sealed screen before
training. The coordinator handoff pattern is documented in the existing
[reranker data guide](README.md#rescreen-review-and-assemble).

Run the teacher and training commands through the lab wrapper below. Transfer
their input over stdin and collect stdout in a restricted local artifact. The
lab wrapper holds the shared research lock, writes the job info next to it for
the life of the job, and emits start and end events on stderr. Count starts of
teacher scoring, training, recovery launches, and standalone latency
benchmarks. A busy lock returns 75 before a start. Keep an aggregate ledger and
enforce the Issue's ceilings before launching a job. Pass a timeout within the
remaining 24-hour and five-day budget. Save the incomplete stream separately
from a complete artifact and verify permissions and a digest before reuse.

```sh
bash reranker/gpu_job.sh teacher "$SECONDS_LEFT" python -B -m reranker.distil_teacher \
  --teacher "$TEACHER_MODEL" < "$GROUPS" > "$TEACHER_SCORES"

python -B -m reranker.distil_prepare --groups "$GROUPS" \
  --validation "$VALIDATION" --teacher-scores "$TEACHER_SCORES" \
  --output "$GROUPS_WITH_SCORES"

bash reranker/gpu_job.sh small "$SECONDS_LEFT" python -B -m reranker.distil_train \
  --arm small --model "$STUDENT_BASE" --training-sha256 "$TRAIN_SHA" \
  --benchmark-teacher "$TEACHER_MODEL" \
  < "$GROUPS_WITH_SCORES" > "$CHECKPOINT"
```

The optional training flag benchmarks the finished student and the teacher
before the process releases the GPU. A standalone timing run uses the same
synthetic pools and the shipping four-passage forward batch. Warm each of the
nine pools once, then measure three repeats with tokenization, transfers,
forward scoring and synchronization. Use the median latency ratio for the
gate and record p95 alongside it.

```sh
bash reranker/gpu_job.sh latency-small "$SECONDS_LEFT" python -B -m reranker.distil_bench \
  --teacher "$TEACHER_MODEL" --arm small --student-metadata "$STUDENT_BASE" \
  --checkpoint-sha256 "$CHECKPOINT_SHA" < "$CHECKPOINT"
```

The student uses tokenizer-native query/passage pairs with one scalar head.
Listwise distillation uses the teacher's within-group distribution and the
positive's position. Hard negatives receive relative ordering supervision.
ModernBERT's optional Triton compilation is disabled for Pascal.
The split excludes singletons and any groups sharing a normalized query or
source document with the fixed #10 held-in groups. Run the full small model
first. The base arm uses rank-8 adapters on the combined QKV and output
projections, with a merged FP32 checkpoint. Use the sealed split only after
locking a qualifying student on dev and latency.

## Evaluation

The dev wrapper verifies the exact #10 pool file and teacher scores and
reproduces the baseline before scoring the student. Dev and held-out share
nDCG@10, anchor counts, deterministic tie-breaking and unknown-judgment
accounting. The held-out scorer accepts coordinator-prepared fixed-pool JSONL
with one row per turn, following `tests/fixtures/rr13-pools.jsonl`. Entries use
the actual reranker query variants and versioned passage text. Supply capture
calls and cache indices when available. Use the product's `rebuild_replay` on
the matching snapshot to recover the versioned pair inputs. Supply the shared
judgments, aliases and confirmed anchors in the same row. Keep raw sources and
preparations private.

```sh
unshare -Urn nice -n 19 "$RESEARCH_PYTHON" -B -m reranker.distil_dev \
  --pools "$DEV_POOLS" --pools-sha256 "$DEV_POOLS_SHA" \
  --dev-teacher "$DEV_TEACHER_SCORES" --arm "$STUDENT_ARM" \
  --student-metadata "$STUDENT_METADATA" --checkpoint "$CHECKPOINT" \
  --checkpoint-sha256 "$CHECKPOINT_SHA"

unshare -Urn nice -n 19 "$RESEARCH_PYTHON" -B -m reranker.distil_holdout \
  --pools "$SEALED_POOLS" --pools-sha256 "$SEALED_POOLS_SHA" \
  --teacher "$TEACHER_MODEL" --arm "$STUDENT_ARM" \
  --student-metadata "$STUDENT_METADATA" --checkpoint "$CHECKPOINT" \
  --checkpoint-sha256 "$CHECKPOINT_SHA"
```

Run outside the product CPU pause. The scorers default to four CPU threads
and accept `--threads` up to eight. The held-out command recomputes both arms,
suppresses library output and writes one aggregate JSON object. Supply a
private output file and keep the teacher's module cache in a private temporary
directory. Apply the same relative margins to held-out nDCG and anchor@1 using
the measured 20-candidate latency ratio.
