# Reranker data preparation

[Research #10](https://github.com/ThreeMonth03/depositarAI-research/issues/10)
uses the B-v4 source and review controls to build a screened bundle for AC-1.
The bundle keeps every surviving catalog group. The screened public pool
supplies most groups and extends hard-negative coverage across Traditional
Chinese, English and mixed queries.
The [model card](MODEL_CARD.md) and `training.toml` document how the
training objective uses mined passages.

## Prepare the candidate pool

Use a private 0700 workspace and 0600 input files. In the examples, shell
variables refer to operator-supplied files and directories outside the checkout.

1. Stage the Taiwan CSV, Data.gov pages, Wikidata entity JSON, and official DRCD
   train file identified by the private B-v4 licence ledger. Add the official
   SQuAD 1.1 train file as `squad.json`. The source adapters check the B-v4
   ledger against the staged bytes and verify the two QA train-file digests.
   Public QA positives come from their original passages. The sources and
   license terms are recorded in the bundle manifest.
2. Export the public catalog corpus from the same sealed bundle as the
   candidate stack. Record the approved publisher IDs in a private JSON
   object, with `name`, `jurisdiction`, and `evidence` for each publisher.
   Review the publisher and its jurisdiction against public evidence before
   recording it. The catalog adapter checks record visibility, activity,
   publisher identity and explicit license. It uses the public metadata
   fields for training passages.
3. Run the adapters and pool assembly.
   The pool command reports counts after the public and active records check,
   explicit licence check, publisher approval and query deduplication.

```sh
umask 077
python -B -m reranker.prepare public --work "$WORK" --inputs "$INPUTS" \
  --b-v4 "$B_V4_LEDGER"
python -B -m reranker.prepare pool --work "$WORK" --snapshot "$CATALOG" \
  --publishers "$PUBLISHERS" --public "$WORK/public-groups.jsonl" \
  --ledger "$WORK/public-ledger.json"
```

## Mine on product CPU and review

Run in an isolated product snapshot with a read-only catalog and index binding,
a separate keyword index and CPU embedding service, and no published ports.
Use the same four-core affinity across the mining process and both services,
low process priority, and CPU-only model options. Keep the same input, batch
size, stack identity and checkpoint directory on resume. Pause the process and
services from 20:00 to 20:50 UTC. Allow time to drain in-flight work before 20:00.

Set `PRODUCT_IDENTITY` to a private JSON object containing the product source
revision in `source` and bundle manifest digest in `catalog`. The miner checks
these against the serving configuration. It calls the native keyword and vector
branches through the product's retrieval pipeline and mines up to two eligible
negatives in fused rank order for each title query. Candidates with a known
matching identity, title alias, resource link or near-duplicate metadata are
removed. B-v4's tag-query and title-token guards also apply, so tag queries and
title queries with no eligible candidate can keep the positive alone.

The highest-ranked topical candidate gets a slot whenever one is available.
The `topical_same_year` type matches the query's explicit year in its title and
`topical` covers other topical candidates. The `year_conflict` type uses an
eligible fused candidate with a single incompatible year in its title and no
mention of the requested year in its passage. When both topical
and year-conflict candidates qualify, the miner keeps the highest-ranked one
from each. Start this version with a fresh checkpoint directory. The miner
reports catalog group coverage and passage and group counts by negative type.

```sh
nice -n 19 python -B -m reranker.mining --threads 4 \
  --work "$MINING" --groups "$WORK/groups.jsonl" --identity "$PRODUCT_IDENTITY"
python -B -m reranker.prepare blind --work "$WORK" \
  --groups "$MINING/mined.jsonl"
```

Give two independent reviewers the same blind packet. Each sees only a card
ID, query, and passage. Review relevance to the explicit query, including
dates and other conditions. Each returns a private JSON object with
`reviewer`, `packet_sha256`, and a `labels` mapping from card ID to
`relevant`, `partial`, `irrelevant`, or `ambiguous`. The arbitrator returns the packet
digest and a label for each disagreement. The review draws up to 20 positives
per source and query language and up to 20 negatives per source, query language
and negative type by default. Each type present contributes cards. The private
key records those strata. A negative stratum with an observed false or
ambiguous negative loses its mined negatives. Partial grades retain the
passage for ordering against its own positive. Reviewed positives must be
graded relevant to stay in the pool.

```sh
python -B -m reranker.prepare review --work "$WORK" \
  --groups "$MINING/mined.jsonl" --key "$WORK/blind-key.json" \
  --first "$REVIEW_ONE" --second "$REVIEW_TWO" --arbitration "$ARBITRATION"
```

## Expand from the screened pool

Start with the earlier catalog-reviewed groups that passed dev, probe and the
coordinator's sealed screen. Use the original source ledger, public catalog
snapshot and publisher approvals. The previous probe output and receipts plus
the coordinator's aggregate counts and drop IDs identify the exact input pool.

The public miner ranks passages in each corpus independently. It combines
character-trigram BM25 and cosine ranks from the pinned B-v4 multilingual CPU
encoder, with one candidate per query. A candidate must appear in both lists.
The miner removes shared record and entity IDs, aliases, lexical and semantic
near-duplicates, and candidates blocked by the B-v4 title and tag rules. The
Wikidata lexical lookup uses both labels to focus retrieval on the named
entity. Public QA candidates come only from screened train passages.

Each surviving catalog record can contribute a format-constrained search and
a publisher-lookup query. These require the corresponding value in the same
approved metadata. The added queries start with a positive passage alone and
pass through the same deduplication and overlap checks.

```sh
nice -n 19 python -B -m reranker.prepare replan --work "$WORK" \
  --groups "$OLD_PROBE_GROUPS" --input-receipt "$OLD_REVIEW_RECEIPT" \
  --receipts "$OLD_DEV_RECEIPT" "$OLD_PROBE_RECEIPT" \
  --sealed-counts "$OLD_SEALED_COUNTS" --sealed-drops "$OLD_SEALED_DROPS" \
  --ledger "$SOURCE_LEDGER" --snapshot "$CATALOG" --publishers "$PUBLISHERS" \
  --cpu-model "$OVERLAP_MODEL" --threads 4
```

## Rescreen, review and assemble

Run the B-v4 normalized exact and lexical and semantic near-duplicate checks
on product CPU with the pinned local B-v4 overlap model. They inspect each
query and the positive and negative titles, passage text, descriptions and
tags. The catalog-record check compares both sides of the group with the
record IDs referenced by the questions. Any check can drop the entire group.
The receipts count groups per check and the retained pool is checked again.
The dev stage also applies B-v4's newest-catalog mirror quarantine. Schedule
enough time before the pause or restart the isolated job from the last split.

```sh
nice -n 19 python -B -m reranker.screen --stage dev --threads 4 \
  --groups "$WORK/candidates.jsonl" --work "$SCREEN" \
  --questions "$DEV_QUESTIONS" --cpu-model "$OVERLAP_MODEL" \
  --snapshot "$CATALOG"
nice -n 19 python -B -m reranker.screen --stage probe --threads 4 \
  --groups "$SCREEN/after-dev.jsonl" --work "$SCREEN" \
  --parent "$SCREEN/dev-receipt.json" --questions "$PROBE_QUESTIONS" \
  --cpu-model "$OVERLAP_MODEL"
nice -n 19 python -B -m reranker.prepare blind --public-only --work "$REVIEW" \
  --groups "$SCREEN/after-probe.jsonl"
```

The public packet uses the same card and private key formats. It requires
positives and at least 100 mined negatives across all three query languages.
Give the packet to two independent reviewers and arbitrate disagreements
using the same label rules. Keep the key with the bundle operator.

The coordinator alone runs the private sealed screen against `after-probe.jsonl`
and returns its aggregate counts and list of group IDs to drop. Question files
stay with the coordinator. Final assembly verifies the receipt chain from
mining through probe screening and applies the blind review and sealed drop
list. It requires at least 2,000 public groups with ordering negatives across
all three query languages.

```sh
nice -n 19 python -B -m reranker.prepare bundle --work "$OUT" \
  --groups "$SCREEN/after-probe.jsonl" --input-receipt "$WORK/replan-receipt.json" \
  --receipts "$DEV_RECEIPT" "$PROBE_RECEIPT" \
  --sealed-counts "$SEALED_COUNTS" --sealed-drops "$SEALED_DROPS" \
  --key "$REVIEW/blind-key.json" --first "$REVIEW_ONE" --second "$REVIEW_TWO" \
  --arbitration "$ARBITRATION" --ledger "$SOURCE_LEDGER" \
  --identity "$PRODUCT_IDENTITY"
```

Save the successful command's JSON output as a private mode-0600 receipt. It
records the screened input SHA-256, the coordinator's aggregate sealed counts,
the retained pool by source, and the final group and passage counts.

Transfer only the two files under `$OUT/bundle` to the training host. Verify
`manifest.json` against the receipt's SHA-256 and `groups.jsonl` against the
manifest. The manifest records provenance and counts by source, query
language, licence and negative type. Review packets, screening inputs,
receipts and intermediate outputs stay private.
