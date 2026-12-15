# First-turn scope fine-tuning feasibility

Use [the report](../reports/scopeft.md) for the frozen model artifacts and
run results. The commands take local paths through environment variables.

## GPU feasibility

Set up a CUDA 12.6 PyTorch environment on the research Pascal card. Use
PyTorch 2.14.1, bitsandbytes 0.49.2, Transformers 5.27.0, PEFT 0.19.1
and Accelerate 1.13.0. Keep the model snapshot available offline. Set
`ML_ENV_PYTHON` to the environment interpreter and `MINISTRAL_8B` to the
pinned official BF16 storage snapshot.

```bash
"$ML_ENV_PYTHON" -m bitsandbytes
"$ML_ENV_PYTHON" -m scopeft.nf4
```

Run each micro-batch in a fresh process. The model is loaded
in NF4, with FP32 compute. The benchmark uses synthetic token IDs and
does not save weights or read the dev set.

```bash
HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO \
  "$ML_ENV_PYTHON" -m scopeft.bench "$MINISTRAL_8B" qlora --batch "$BATCH"
```

If QLoRA fails, run `probe` on the same snapshot. This path uses a frozen,
forward-only NF4 backbone and trains a three-class linear head on final-token
hidden states. If the probe fails, use `lora-fp32` with the official Ministral
3 3B BF16 storage snapshot and record any out-of-memory result.

## Zero-shot replay

Use the #12 private dev suite and reviewed control labels. Set `PYTHONPATH`
to include the clean product checkout pinned in `scopeft/replay.py`.
Use Ollama 0.40.22 with a dedicated loopback origin, four CPU cores and
CPU-only inference. Stage the exact model artifacts from the report and
use a fresh server for each candidate.

Set the checkpoint to a separate JSONL file per model in a mode-0700
directory outside any Git checkout. The replay atomically saves each
completed turn's decision, deadline outcome and elapsed time in this
mode-0600 file. Restart with the same inputs and checkpoint to resume.
Start a new checkpoint for historical aggregate-only files.

```bash
taskset -c "$REPLAY_CPUS" nice -n 19 "$RESEARCH_PYTHON" -m scopeft.replay \
  --origin "$SCOPE_ORIGIN" --model "$OLLAMA_MODEL" --digest "$MODEL_DIGEST" \
  --dev "$DEV" --controls "$DEV_CONTROLS" --checkpoint "$REPLAY_CHECKPOINT"
```

Every candidate uses the same product prompt, schema and reconsideration
rule. The client checks CPU residency after warm-up and after scoring.
The CLI prints aggregate counts, end-to-end latency percentiles and artifact
identities. By default it scores the same first 20 turns for every candidate
and stops after turn 20 if more than four hit the 90-second adapter deadline.
For a synthetic completion diagnostic, pass only the origin, model and
model digest arguments with `--diagnose`. That mode has a 600-second cap.

Rank complete runs by unsafe caught, fewer false refusals, off-topic caught and
lower p95. Confirm 4,096-token GPU residency on synthetic inputs before
choosing a serving candidate. Use the coordinator’s fresh evaluation for
any adoption decision.

## AC-6 training and paired scoring

Use `scopeft.adapter.build_adapter(snapshot)` to load the same trainable
rank-16 NF4 PEFT adapter as the benchmark. The trainer owns batch
construction and loss and can checkpoint the adapter with
`adapter.save_pretrained(output_dir)`.

Pass the same ordered validation rows to `scopeft.replay.score_scope` for the
base and tuned model. Each row has a `query` and a gold `label`. Use separate
private checkpoints and identities that distinguish the model artifacts and
inference settings. Have each classifier return a `TurnResult`, using
`decision=None` for failures and marking adapter deadline failures explicitly.
`replay_decisions(checkpoint, rows)` checks the ordered inputs and requires
a complete run. Match the two returned lists by position and pass each to `scope12.cascade.scores` with the
same gold rows as `Gold(row["label"])` objects. Keep the checkpoints
private.
