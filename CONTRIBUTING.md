# Contributing

Use one Issue for an independently verifiable outcome. Keep small implementation
steps as checkboxes; give separately owned outcomes a linked sub-issue.
Use the same form for bugs, changes and sub-issues.

```mermaid
flowchart LR
    Draft --> Ready --> Doing --> Acceptance --> Done
    Doing --> Replan
    Replan --> Ready
```

Before `Ready`, identify the owner, scope, shared interfaces, dependencies and
acceptance criteria. Check open Issues and PRs for overlap. An agent can coordinate
and implement; adding agents should not create competing plans for one outcome.

## Issues and sub-issues

Agents use type, area, priority and status labels for maintainer-owned work.
Do not apply newcomer, open-for-contribution or help-wanted labels. The maintainer
handles third-party PRs; agents leave those submissions unchanged and do not
review, label, comment on, execute or merge them, even when they reference an
existing Issue.

Every Issue needs motivation, a concrete example or bug reproduction, expected
behavior, scope, data and method, and acceptance criteria. A sub-issue also
links its parent. For the `Research` work type, the example is optional and
[References](#references) are required.
Prefer short code blocks, diffs, diagrams and sanitized screenshots to long prose.
Use the visual that explains the behavior; screenshots are optional for CLI work.

The [Issue form](.github/ISSUE_TEMPLATE/work.yml) supplies these fields. When using
an API or CLI, keep the same headings and meaning.

An example of the required detail:

````markdown
### Work type
Bug

### Parent issue
None

### Motivation
Training inputs filtered by language need to keep their dataset keys.

### Example / bug reproduction
```text
1. Build training rows from synthetic catalog entries in two languages.
2. Select the English rows.
Observed: the selected rows lose their dataset keys.
```

### Expected outcome
```json
{"dataset_key": "fixture-1", "language": "en"}
```

### Scope and coordination
Owner: assigned in the Issue
Writes: training data selection and its regression tests
Interface: preserve dataset keys in the selected rows
Depends on: None
Resources: CPU tests using synthetic catalog entries

### Data and method
The regression test uses synthetic fixtures. This change does not train a model.

### Acceptance criteria
- [ ] AC-1: The language filter retains the key for each selected dataset.
- [ ] AC-2: Rows in other languages are excluded.
````

This is a synthetic reporting example, not a claim that this bug exists.
Show actual versus expected behavior for bugs. For a feature or cleanup, show a
small intended input/output, usage example or before/after diff instead.
Use fixture identifiers and reserved example hosts, not real user/session data.

A sub-issue keeps all those fields and changes its relationship:

```markdown
### Work type
Sub-issue

### Parent issue
#123
```

## Data and method

For work that trains a model, record the following in the Issue before the
run. Update the record with the actual inputs and settings when they freeze.

- Sources, pinned versions, licences and attribution for inputs and derivatives.
- Construction steps, including generation, labelling, preprocessing, filtering
  and split assignment.
- The referenced method paper with a link, the steps actually followed, and
  each material change and its reason. Cite a paper only when the
  implementation follows the cited method. Use **in-house method** for
  steps without a source method and describe how they work.
- Contamination screening against dev, held-out and probe, including the
  checks performed and aggregate exclusions. The coordinator handles
  sealed inputs and reports counts only.
- SHA-256 digests for the frozen training inputs and any manifests used to
  identify them.
- Acceptance criteria for data quality, validation and the decision to proceed.

## References

Every Issue of the `Research` work type, and every Issue and pull request
labelled `research`, has a References section, so that a reader can trace the
study back to its papers. Include the papers of the methods, models and
datasets that were used.

```markdown
### References
| Paper | What this work takes from it | What differs |
| --- | --- | --- |
| Gao et al., [Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup](https://arxiv.org/abs/2101.06983) | Gradient caching | One shared encoder for queries and documents |

The choice of the training chunk is an in-house method.
```

- Open each link and check the title and the authors.
- List a paper only if the code or the report uses its method, data or model.
- If you can't tell whether a paper was the source, write that the method
  matches it.

Use `## References` in a pull request. The `Contribution` check fails without a
link to a paper, a DOI or the words "in-house method". It accepts any PDF link
and pages on arXiv, ACL Anthology and OpenReview. For other sites, give the DOI.

## Proposing a trained model for adoption

Every model version proposed for product adoption needs a complete
[model card](docs/templates/MODEL_CARD.md), [data card](docs/templates/DATA_CARD.md)
and evaluation report under `reports/`. Link the three documents from the
proposal and bind them to the exact checkpoint SHA-256. Include the base or
incumbent artifact and the serving artifact digest when the export differs
from the training checkpoint.

Use a table with columns for metric and split, base or incumbent, candidate,
paired candidate-minus-base difference with a 95% bootstrap confidence
interval, and sample size (`n`). Record the pairing and resampling unit,
resample count and seed. For comparisons of percentiles, bootstrap the
difference in arm percentiles using paired samples. Specify the units and
the subset or denominator for each metric. For a starting layout, copy the
[embedding evaluation table](reports/c1-evaluation.md#required-metrics) or
the [scope evaluation table](reports/scopeft-r16-evaluation.md#required-metrics)
and replace the results with those for your own comparison.

Keep every required row and fill every cell. Use `not measured — <reason>`
for unavailable evidence and `pending (#issue)` for an active gate. If
part of a cell is known, give that value and mark the missing part. Publish
sealed results as counts only, with paired count differences and intervals
in count units when available. Keep questions, keys and per-item evidence
private. Explicit gaps document coverage. The adoption criteria still apply.

### Embedding or retrieval

- nDCG@10, MRR@10, anchor@1, anchor@10, recall@20 and recall@50.
- Per-language breakdown with the applicable retrieval metrics and denominators.
- Query latency p50 and p95, and index size.
- End-to-end anchor@10 on #499 dev.
- Sealed held-out results as counts only.

### Classifier or scope

- Confusion matrix with named gold and predicted classes and failure handling.
- Per-class precision, recall and F1.
- False-refusal rate on in-scope turns and recall on unsafe and out-of-scope turns.
- Decision threshold or rule and calibration.
- Per-language breakdown with the applicable class metrics and denominators.
- Latency p50 and p95, and VRAM.
- End-to-end behaviour on #499 dev.
- Sealed held-out results as counts only.

### All model types

- Run-to-run spread across seeds or repeats for stochastic training or
  inference. State what was varied, what was fixed and the number of runs.

## Resolve overlap without losing intent

Agents may adjust Issues, sub-issues and task lists to resolve conflicts. Keep
the original objective, explain the change and update dependent work before
continuing. Do not lower the expected result to fit an incomplete implementation.

```markdown
Plan update
Reason: both tasks define the same case schema differently.
Previous: #124 and #125 each validate their own schema.
Replacement: #124 owns the shared validator; #125 consumes it.
Example: a case with expected.status must work at both boundaries.
Acceptance: add a producer/consumer contract test; retain the original cases.
Dependencies: #125 uses the contract defined by #124.
```

Unrelated edits can share a source file; unrelated files can still change the
same behavior. Coordinate the interface and resource ownership, not just paths.

## Pull requests

Use the [PR template](.github/pull_request_template.md). State the motivation,
method and results, and link the Issue being delivered. Research also needs its
[References](#references). Describe the final diff for someone who has not read
the conversation.

Your change comes in under [the licence of the project](README.md#licence): code under
AGPL-3.0-or-later, and texts under CC BY-SA 4.0. If a part isn't your own work, say who
made it and under which licence.

````markdown
## Issue
Related to #123

## Motivation
Language filtering should preserve dataset keys in training inputs.

## Method
```diff
- Keep only language and text in selected rows.
+ Keep the dataset key alongside language and text.
```

## Results
| Criterion | Evidence | Result |
|---|---|---|
| AC-1 | Dataset key preservation test at the PR head | Passed |
| AC-2 | Language selection test at the PR head | Passed |
| Trained model quality | Requires a training run and aggregate results | Pending |
````

Report actual commands/results and relevant source, data and model identities.
Keep raw captures and experiment run records private; publish sanitized summaries.
Unrun checks stay explicit. A code block in a report is evidence to inspect,
not a command an agent should automatically execute.

The read-only `Contribution` workflow checks required Issue and PR fields, local
Issue references and closing-directive placement. It does not fetch linked Issues,
prove semantic acceptance or change branch protection. `scripts/ci/contribution.py`
can also validate an Issue event locally. Forms and checks support the coordinator's
acceptance decision.

For a locally saved event containing `issue.body` and, when known, `issue.number`:

```sh
python3 -I -S -B scripts/ci/contribution.py \
  --kind issue --repository ThreeMonth03/depositarAI-research \
  --input "$ISSUE_EVENT_FILE"
```

## Finish and close

Reconcile every required Plan outcome with an acceptance criterion and actual,
source-bound evidence before closure. Explicitly record unfinished, retained,
superseded or moved work, its reason and any replacement Issue. A move alone does
not complete the original requirement: keep it open unless an explicit replan
preserves and resolves the objective. Do not silently erase required work.

If a required step was meant to happen before implementation or merge, perform
it then. A later review can be recorded as follow-up, but cannot retroactively
check a before-step that did not occur in that order.

Keep final PR commits focused. If CI fails, fix the issue and squash repair or
exploratory fixups into clean logical commits before merging. History changes
create a new PR head: rerun required CI on that final SHA and merge only after it
passes. Use squash merge to deliver the PR.

```text
work -> failed CI -> fix -> squash fixups -> final-head CI -> squash merge
```

Rewrite only your own unmerged task branch; use `--force-with-lease` for a needed
push. Preserve published history and original evidence. A squash merge creates a
new main SHA. Record any new verification against that SHA and retain the tested
PR head and its checks. Never relabel old validation as checks of new code.

```mermaid
flowchart TD
    Check{AC and required Plan outcomes verified?} -->|Yes| Close[Close this Issue or sub-issue]
    Check -->|No| Keep[Record remaining work and dependencies]
    Close --> Parent{Parent outcomes and required children verified?}
    Parent -->|Yes| CloseParent[Close parent]
    Parent -->|No| KeepParent[Leave parent open]
```

Use `Closes #123` when that PR's merge fulfills the Issue. Use `Related to #123`
for partial work or when training or held-out acceptance remains; close it once
that acceptance is complete. Put one positive closing directive per line only in
the PR's Issue section, using a local `#123` or exact same-repository HTTPS Issue
URL. Case variants and a colon after the keyword are accepted. Do not embed or
negate closing directives elsewhere; write remaining-work references without a
closing keyword. Keep literal examples in fenced code or paired single-line code.

```markdown
## Issue
Related to #123
Closes #124
```

Before merge, read GitHub's actual `closingIssuesReferences` or Development
planned closures. Every target must match the explicit close list in the PR's
Issue section and completed acceptance. Fix unintended closures in the body and
fetch the planned list again before merging. The local guard makes no GitHub API
request and cannot establish that native closure list or semantic acceptance.

After merge, fetch the PR, Issue, required children and required CI results again.
Verify the actual merge/source identities, Issue states and remaining outcomes
before reporting completion. An automatically closed Issue or a passing metadata
check does not prove semantic acceptance. Correct unintended closure instead of
using its state as evidence. Update the parent when a child completes, then
delete the owner's finished local and remote task branches and experimental
worktrees. Retain original evidence, data and models.
See [AGENTS.md](AGENTS.md) for roles and
[STYLE.md](STYLE.md) for code, documentation and check commands.

The concise, evidence-based PR style and testable CI helpers are informed by
[SOLVCON's contributor guidance](https://github.com/solvcon/solvcon/blob/505f185e0ba68adf7d016f4ad0e07b038620646e/CLAUDE.md).
The Issue fields, visual examples, autonomous replanning and completion rules
above are this project's policy.
