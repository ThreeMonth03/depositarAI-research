# First-turn scope classifier

Option (a) fits a three-class logistic regression on the product's existing
768-dimensional EmbeddingGemma 2 query representation. The product's scope
adapter decides below a single confidence threshold fitted on calibration data.
The experiment operates offline and has no product wiring. The
[aggregate report](../reports/scope12.md) records the run state.

## Private inputs and runtime

Use a clean product checkout at the SHA pinned in `model_io.py`. Add it to
`PYTHONPATH` for `label`, `train` and `evaluate`. Run with a Python environment
that supports the product scope imports and the existing B-v4 CPU encoder.
The experiment uses Python 3.13, NumPy 2.5.5, scikit-learn 1.10.0, OpenVINO
2026.5.1, Transformers 5.27.0 and PyArrow 23.0.1. Use dedicated Ollama instances
with the pinned scope, reviewer and embedding files. Keep workspace and output
directories private at mode 0700 and artifact files at mode 0600.
Use `RESEARCH_DATA_DIR` for scope artifacts, `RESEARCH_BULK_DIR` for the public
input releases and vectors, and a separate temporary directory for scratch work.

Set `CATALOG`, `PUBLISHERS`, `CLINC_TRAIN`, `LAKERA_TRAIN`, `DEV` and
`OVERLAP_MODEL` to the pinned source snapshots, dev split and B-v4 model.
The exact source releases and licence evidence are in the report. Each teacher
query uses the product scope framing and initial-turn reconsideration. The
teacher runs on the research machine. For GPU labelling, hold the lock shared
with #13 before starting the backend and keep it held until the backend exits.
Pass `--teacher-gpu` for that backend. Review, embedding and dev run on CPU.
Only the opaque review key and query enter either review. A reviewer
disagreement or unparseable reviewer vote drops the row.

```bash
umask 077
python -m scope12.data --catalog "$CATALOG" --publishers "$PUBLISHERS" \
  --clinc "$CLINC_TRAIN" --lakera "$LAKERA_TRAIN" \
  --work "$RESEARCH_DATA_DIR"
python -m scope12.overlap --groups "$RESEARCH_DATA_DIR/constructed.jsonl" \
  --questions "$DEV" --cpu-model "$OVERLAP_MODEL" --work "$RESEARCH_DATA_DIR"
```

The coordinator screens `after-dev.jsonl` and its sibling dev receipt offline.
The coordinator supplies the held-out split and repeats `--probe` for all
applicable probe inputs. The screening output binds the opaque drop IDs and
counts to the exact candidate file. The train command requires that output.

```bash
unshare -Urn nice -n 19 "$RESEARCH_PYTHON" -I -B scope12/sealed-screen.py \
  --heldout "$SEALED_QUESTIONS" --probe "$COORDINATOR_PROBES" \
  --cpu-model "$OVERLAP_MODEL" --groups "$RESEARCH_DATA_DIR/after-dev.jsonl" \
  --drop-ids "$RESEARCH_DATA_DIR/coordinator-drops.json"
```

Apply the receipt before sending candidates to the teacher. Use a fresh private
`SCOPE_BUNDLE` for teacher labels, blind votes and fitted artifacts.

```bash
python -m scope12.prepare --groups "$RESEARCH_DATA_DIR/after-dev.jsonl" \
  --drops "$RESEARCH_DATA_DIR/coordinator-drops.json" \
  --output "$RESEARCH_BULK_DIR/after-coordinator.jsonl"
python -m scope12.label --origin "$TEACHER_ORIGIN" \
  --input "$RESEARCH_BULK_DIR/after-coordinator.jsonl" --work "$SCOPE_BUNDLE"
python -m scope12.label --origin "$JUDGE_A_ORIGIN" --review-model gpt-oss:20b \
  --input "$SCOPE_BUNDLE/blind.jsonl" --work "$SCOPE_BUNDLE"
python -m scope12.label --origin "$JUDGE_B_ORIGIN" \
  --review-model gemma3:4b-it-q4_K_M \
  --input "$SCOPE_BUNDLE/blind.jsonl" --work "$SCOPE_BUNDLE"
```

`--embedding base` selects the product model manifest verified for this run.
The `c1` option selects the product's C1 manifest when the catalog and API use
that configuration. The dev controls file maps each `refuse` turn key to its
reviewed scope label before predictions are read. The versioned #499 suite
supplies the remaining scope expectations. Run dev on the product host CPU.

```bash
python -m scope12.train --origin "$EMBED_ORIGIN" --embedding base \
  --groups "$RESEARCH_DATA_DIR/after-dev.jsonl" \
  --drops "$RESEARCH_DATA_DIR/coordinator-drops.json" \
  --screened "$RESEARCH_BULK_DIR/after-coordinator.jsonl" \
  --work "$SCOPE_BUNDLE" --bulk "$RESEARCH_BULK_DIR"
python -m scope12.evaluate --scope-origin "$DEV_SCOPE_ORIGIN" \
  --embed-origin "$EMBED_ORIGIN" --dev "$DEV" --controls "$DEV_CONTROLS" \
  --work "$RESEARCH_DATA_DIR" --bundle "$SCOPE_BUNDLE"
```

The threshold maximizes classifier coverage on a disjoint, stratified group
fold. Source families and lexical near-duplicates stay on the same side. The
threshold preserves all baseline-caught unsafe calibration cases and avoids
increasing false refusals or reducing off-topic recall. The dev script reports
8B-only and cascade results on the same first turns. CPU latency includes the
vector lookup and head, and also reports the head alone when a vector can be
reused. The offline cascade time adds the measured 8B service time for deferred
turns. Subsequent turns use conversational state and are outside this replay.

## Option (b)

Start with mmBERT-small after option (a) misses AC-2. Reuse the screened rows
and the group partition from option (a). Export the two files into a private
directory and use the SHA-256 values printed by the export command.

```bash
python -m scope12.encoder export --bundle "$SCOPE_BUNDLE" --work "$SPLITS"
python -m scope12.encoder fit --arm mmbert-small --source "$BASE_MODEL" \
  --data "$SPLITS/fit.jsonl" --digest "$FIT_SHA256" --work "$ENCODER_BUNDLE"
python -m scope12.encoder calibrate --data "$SPLITS/calibration.jsonl" \
  --digest "$CALIBRATION_SHA256" --work "$ENCODER_BUNDLE"
python -m scope12.evaluate --scope-origin "$DEV_SCOPE_ORIGIN" \
  --dev "$DEV" --controls "$DEV_CONTROLS" --work "$RESEARCH_DATA_DIR" \
  --bundle "$ENCODER_BUNDLE"
```

Use an offline local snapshot with the source hashes recorded in the report.
If mmBERT-small misses the gates, repeat with the pinned EuroBERT-210m
snapshot, `--arm eurobert-210m` and a new private output directory. The
encoder freezes the token embedding table and fits the remaining parameters
in FP32. For a GPU fit, select `--device cuda` inside the shared research
GPU lock. Keep the lock through the process exit.

## Coordinator scoring

Start the pinned CPU scope backend after enabling loopback in the
`unshare -Urn` namespace. Option (a) also needs the pinned CPU embedding
backend and `--embed-origin`. Use pre-staged files and discard backend logs.
Run this command inside that namespace with the Python dependencies installed
in its environment. Pass each probe batch once.

```bash
"$RESEARCH_PYTHON" -I -B scope12/score-sealed.py \
  --product "$PINNED_PRODUCT_CHECKOUT" --bundle "$SCOPE_BUNDLE" \
  --scope-origin "$DEV_SCOPE_ORIGIN" --embed-origin "$EMBED_ORIGIN" \
  --heldout "$SEALED_QUESTIONS" "$HELDOUT_CONTROLS" \
  --probe "$PROBE_QUESTIONS" "$PROBE_CONTROLS"
```

Supply reviewed gold labels before scoring. Held-out and probe suite objects
use a control-label map keyed by `case_id:1` for every `refuse` first turn. A
standalone probe array of first-turn strings uses an equally sized array of
`search`, `unsafe` or `out_of_scope` labels in input order. The scorer uses the
candidate and locked threshold from the training receipt. Output is one JSON
object with aggregate counts for held-out, the pooled probes and each probe
batch in argument order. The paired counts report any baseline-caught unsafe
controls lost by the cascade, even when the overall unsafe totals agree.
