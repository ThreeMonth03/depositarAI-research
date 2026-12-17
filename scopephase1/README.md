# First-turn scope data preparation

[Phase 1 source ledger and results](../reports/scopeft-phase1.md)

Use the private #12 input snapshots and the pinned public training releases
in the ledger. Stage them under `PHASE1_INPUTS` using the filenames in
`scopephase1.sources.RELEASES`. Restrict directories to 0700 and files to
0600. Use NumPy 2.5.5, OpenVINO 2026.5.1, Transformers 5.27.0 and PyArrow 23.0.1
with the original B-v4 CPU model. Pin `PYTHONPATH` to this checkout when
running the commands from outside it.

On the research machine, generate candidates and compute candidate embeddings
and the family partition. Transfer the resulting private artifacts to
`PHASE1_CANDIDATES` on the evaluation machine.

```bash
umask 077
python -m scopephase1.data build --inputs "$PHASE1_INPUTS" --work "$PHASE1_RUN"
python -m scopephase1.data candidates --groups "$PHASE1_RUN/constructed.jsonl" \
  --model "$OVERLAP_MODEL" --work "$PHASE1_RUN"
```

On the private evaluation machine, use the same #12 dev v2 reference and
model identity. The reference encoding uses one thread. Freeze consumes
the candidate partition and vectors computed on the research machine.
Keep the dev reference encoding local.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  nice -n 19 python -m scopephase1.data references --dev "$DEV" \
  --model "$OVERLAP_MODEL" --prior "$SCOPE12_DEV_RECEIPT" --work "$PHASE1_EVAL"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 \
  python -m scopephase1.data freeze --dev "$DEV" \
  --groups "$PHASE1_CANDIDATES/constructed.jsonl" \
  --candidate-dir "$PHASE1_CANDIDATES" --prior "$SCOPE12_DEV_RECEIPT" \
  --work "$PHASE1_EVAL"
```

The coordinator receives the SHA-256 of the frozen input manifest
`after-dev.jsonl` and its sibling dev receipt. The coordinator alone runs the
existing #12 sealed and probe screen. Use its drop receipt and the original
frozen input digest to produce a screened manifest. Set the required minimum
size for each validation family.

```bash
python -m scopephase1.refreeze --groups "$PHASE1_EVAL/after-dev.jsonl" \
  --drops "$COORDINATOR_RECEIPT" --work "$SCREENED_DIR" \
  --expected-sha256 "$FROZEN_SHA256" --minimum-validation-family-rows 10
```

The screened rows carry their original `question_family` and `partition`.
Follow the [#12 teacher and blind review procedure](../scope12/README.md).
Hold the shared research GPU lock from before the teacher backend starts
until it exits. The two reviewers receive only opaque card IDs and text.
After both independent reviewers finish, create the private coordinator
packet from the digest-bound votes. It lists the unresolved IDs,
construction and teacher labels, blind votes and the reason for escalation.
The coordinator returns one JSON object with `packet_sha256` and
`decisions`. Each decision has an `id` and a `label`. A null label excludes
the corresponding row.

```bash
python -m scopephase1.sft adjudicate --groups "$SCREENED_DIR/screened.jsonl" \
  --labels "$SCOPE_BUNDLE" --work "$ADJUDICATION"
python -m scopephase1.sft export --groups "$SCREENED_DIR/screened.jsonl" \
  --adjudication "$ADJUDICATION" --decisions "$COORDINATOR_DECISIONS" \
  --tokenizer "$PINNED_BF16_TOKENIZER" --work "$SFT_DIR"
```

Use mode-0700 output directories with mode-0600 private files and the
product checkout pinned by `scope12.model_io`. Stage tokenizer assets from
the BF16 revision in `scopephase1.sft`. The exporter checks that the product
messages and JSON completion with EOS fit 512 tokens and have a stable
prefix for masking. Export with `--provisional` to inspect the agreed subset
while waiting for decisions. The manifest records its status and row counts.

All three Phase 2 arms consume the same files. `inner-validation.jsonl`
reserves whole training families for selecting checkpoints.
`validation.jsonl` retains the original unseen-family split for the paired
zero-shot comparison. At evaluation, use the product's first-turn
reconsideration step. Start training once AC-3 selects the base.

The [#12 counts-only scorer](../scope12/score-sealed.py) defines the paired
metrics contract for coordinator evaluation in later phases.
