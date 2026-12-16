# Shared first-turn scope tools

Use these helpers for the active scope fine-tuning line. The
[#12 report](../reports/scope12.md) links the archived classifier experiment.

## Teacher and blind review

Use the product revision pinned in `model_io.py` on `PYTHONPATH` and a
private workspace. Apply the coordinator's exclusions before labeling.
Set `SCOPE_BUNDLE` to a fresh private directory for teacher and blind review
outputs. Run the teacher with the product's scope framing and initial-turn
reconsideration. If the teacher runs on the research GPU, hold the shared GPU
lock for the full backend lifetime and pass `--teacher-gpu`. Use CPU review
backends. Send each reviewer only the opaque card ID and question text.

```bash
python -m scope12.label --origin "$TEACHER_ORIGIN" \
  --input "$SCREENED_GROUPS" --work "$SCOPE_BUNDLE"
python -m scope12.label --origin "$JUDGE_A_ORIGIN" --review-model gpt-oss:20b \
  --input "$SCOPE_BUNDLE/blind.jsonl" --work "$SCOPE_BUNDLE"
python -m scope12.label --origin "$JUDGE_B_ORIGIN" \
  --review-model gemma3:4b-it-q4_K_M \
  --input "$SCOPE_BUNDLE/blind.jsonl" --work "$SCOPE_BUNDLE"
```

Set `SCREENED_GROUPS` to the screened input manifest. Keep all inputs and
individual outputs private.

## Coordinator tools

The coordinator can reuse the [overlap screen](sealed-screen.py) and the
[counts-only scorer](score-sealed.py) under the active line's evaluation
protocol. Publish aggregate counts only.
