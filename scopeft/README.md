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

Prepare the public-source training subset from the digest-bound Phase 1
manifest and screened provenance on the evaluation machine.

```bash
"$RESEARCH_PYTHON" -m scopeft.public_train \
  "$SFT_MANIFEST" "$SCREENED_ROWS" "$PUBLIC_TRAIN"
```

Use the Phase 0 environment and GPU lock for fitting. Pass the frozen
manifest, public-source train split and pinned tokenizer to the GPU worker.
Keep both validation folds on the evaluation machine. The trainer saves
rank-16 PEFT checkpoints after complete epochs.

```bash
HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO \
  "$ML_ENV_PYTHON" -m scopeft.fit "$MINISTRAL_8B" "$TOKENIZER" \
  "$SFT_MANIFEST" "$PUBLIC_TRAIN" "$FIT_OUTPUT"
```

On the evaluation machine, export each checkpoint using the pinned llama.cpp
`b12532` source and a CPU Python environment with PyTorch, Transformers,
NumPy and safetensors. The tokenizer directory also contains the base
configuration. Stage the adapter in a private Ollama store containing the
unchanged AC-3 base manifest and its blobs. The printed digest identifies
the resulting adapter-backed model manifest.

```bash
HF_HUB_OFFLINE=1 "$CONVERTER_PYTHON" -m scopeft.export_adapter \
  "$LLAMA_SOURCE" "$TOKENIZER" "$PEFT_CHECKPOINT" "$GGUF_ADAPTER"
"$RESEARCH_PYTHON" -m scopeft.stage_adapter \
  "$REPLAY_STORE" "$GGUF_ADAPTER" "$ADAPTER_TAG"
```

Use the same isolated CPU runner and checkpoint controls as AC-3. Measure
each eligible epoch on `inner-validation` and prefer more unsafe caught,
fewer false refusals, more off-topic caught and then the earlier epoch.
Freeze the checkpoint selection before evaluating the `validation` fold.
Give each arm and split its own private checkpoint. Replace the Phase 1
inputs with `--dev "$DEV" --controls "$DEV_CONTROLS"` for the `dev` replay.

```bash
taskset -c "$REPLAY_CPUS" nice -n 19 "$RESEARCH_PYTHON" \
  -m scopeft.compare replay validation --origin "$SCOPE_ORIGIN" \
  --model "$OLLAMA_MODEL" --digest "$MODEL_DIGEST" \
  --manifest "$SFT_MANIFEST" --screened "$SCREENED_ROWS" \
  --checkpoint "$REPLAY_CHECKPOINT"
"$RESEARCH_PYTHON" -m scopeft.compare compare validation \
  --manifest "$SFT_MANIFEST" --screened "$SCREENED_ROWS" \
  --base "$BASE_CHECKPOINT" --adapter "$ADAPTER_CHECKPOINT"
```

The comparison uses the AC-3 scorer and deadline gate. It reports improved
and regressed exact-label decisions overall and by gold class. Exclusion by
the gate leaves the pair incomplete. A passing family comparison requires
fewer false refusals with preserved unsafe and off-topic recall. A tie ends
AC-6 without advancing the adapter to the coordinator's adoption gate.

## AC-8 merged GGUF and served replay

Use the pinned Hugging Face BF16 storage snapshot with its original
four safetensors shards and tokenizer files. Place the snapshot commit in
its `revision` file. Build the CPU `llama-quantize` target from the same
llama.cpp revision used for adapter export. Set `GGUF_OUTPUT` to a new
file in a mode-0700 directory. The merge applies the selected PEFT
checkpoint in FP32, exports the text model as an intermediate F16 GGUF
and quantizes it to Q4_K_M.

```bash
HF_HUB_OFFLINE=1 taskset -c "$REPLAY_CPUS" nice -n 19 \
  "$CONVERTER_PYTHON" -m scopeft.merge_served "$LLAMA_SOURCE" \
  "$LLAMA_QUANTIZE" "$MINISTRAL_8B" "$PEFT_CHECKPOINT" "$GGUF_OUTPUT"
"$RESEARCH_PYTHON" -m scopeft.stage_served "$REPLAY_STORE" \
  "$GGUF_OUTPUT" --num-ctx 4096
```

Populate the private replay store from a read-only copy of the live base
manifest and its referenced blobs. The staging command carries forward
the original template, parser and parameter layers and saves the
candidate Modelfile beside the GGUF. Its receipt records both manifests,
both GGUF digests and the Modelfile digest. Serve the store through an
isolated CPU-only Ollama with the live scope context length. Use the
zero-shot replay command above once per model, with separate checkpoints
and `--shared-server` if both models stay loaded.
Set the same `--deadline-seconds` for both arms if the CPU runner needs
more time per completion than the AC-3 default.

The HF reference also uses the product adapter's prompt, schema and
reconsideration rules. It takes the rendered first-turn prompt from the
isolated Ollama base and performs greedy JSON-constrained completion in
Transformers 5.27.0 with PEFT. It uses the NF4 double-quantized base with
cached FP32 dequantization for CPU inference. Install bitsandbytes, PEFT,
Accelerate and lm-format-enforcer in the reference environment. Keep the
development inputs and all three replay checkpoints on the evaluation
host. The reference can batch independent greedy requests and share the
cached system prefix. Measure served latency with sequential Ollama
requests.

```bash
HF_HUB_OFFLINE=1 taskset -c "$REPLAY_CPUS" nice -n 19 \
  "$ML_ENV_PYTHON" -m scopeft.hf_reference --origin "$SCOPE_ORIGIN" \
  --snapshot "$MINISTRAL_8B" --adapter "$PEFT_CHECKPOINT" \
  --dev "$DEV" --controls "$DEV_CONTROLS" --checkpoint "$HF_CHECKPOINT" \
  --batch-size 8
"$RESEARCH_PYTHON" -m scopeft.served_agreement \
  --dev "$DEV" --controls "$DEV_CONTROLS" --hf "$HF_CHECKPOINT" \
  --prior-base "$PRIOR_BASE_CHECKPOINT" --base "$SERVED_BASE_CHECKPOINT" \
  --candidate "$SERVED_CHECKPOINT" --candidate-digest "$MODEL_DIGEST"
```

The scorer requires every ordered dev turn. A missing decision on either
side counts as a disagreement. Use freshly warmed CPU p50 and p95 for
both Ollama models. The GPU deployment check and the coordinator's fresh
adoption gate are separate runs.
