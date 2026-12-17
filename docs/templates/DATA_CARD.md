# Data card

Use one card per frozen training dataset. This structure adopts the provenance,
composition, process and use fields from Gebru et al.'s
[Datasheets for Datasets](https://arxiv.org/abs/1803.09010) and the
[Hugging Face dataset card guide](https://huggingface.co/docs/datasets/en/dataset_card).

## Motivation

Describe the dataset's research task and the kind of coverage it provides.

## Sources and licences

List each source, pinned version, licence, attribution and applicable terms
for derivatives. For generated data, record the generator version and terms.

## Composition

Report counts by source and split, the language split, the label split and
the unit counted. State how missing labels or languages were handled.

## Collection and generation process

Describe candidate construction, labelling and review, family or group
assignment, and who or what produced and adjudicated labels.

## Preprocessing and filtering

Describe transformations, selection, filtering, truncation and counts
before and after each material step.

## Deduplication and contamination results

Document within-dataset deduplication and screening against dev, held-out
and probe. Include match rules, exclusions and recheck counts. Publish
sealed results as counts only.

## Digests

Record SHA-256 for the exact training input, the source or split manifests,
and material derived inputs. Link to pinned code and configuration.

## Intended use

Describe the intended task, population and approved uses.

## Known limits

Describe coverage and label limitations and any screening gaps.
