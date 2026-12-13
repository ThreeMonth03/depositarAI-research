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
existing #12 sealed and probe screen. Once its drop receipt is available,
use the unchanged #12 preparation to verify and apply it.

```bash
python -m scope12.prepare --groups "$PHASE1_EVAL/after-dev.jsonl" \
  --drops "$COORDINATOR_RECEIPT" --output "$LABEL_INPUT"
```

The screened rows carry their original `question_family` and `partition`.
Follow the [#12 teacher and blind review procedure](../scope12/README.md).
Hold the shared research GPU lock from before the teacher backend starts
until it exits. The two reviewers receive only opaque card IDs and text.
Apply `scope12.label.resolve` to the teacher decisions and both complete
review files. Keep the partition attached after exclusions and adjudication.
The [#12 counts-only scorer](../scope12/score-sealed.py) defines the paired
metrics contract for coordinator evaluation in later phases.
