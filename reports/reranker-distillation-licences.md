# Issue 13 licence and provenance ledger

| Role | Publisher and checkpoint | Licence | Experiment status |
| --- | --- | --- | --- |
| Teacher | NVIDIA, Llama Nemotron Rerank 1B v2 | OpenMDW-1.1, with Llama 3.2 Community License identified by NVIDIA | Shipping revision, fingerprinted in the recipe |
| Student 1 | Johns Hopkins University CLSP, mmBERT-small | MIT | First arm |
| Student 2 | Johns Hopkins University CLSP, mmBERT-base | MIT | Second arm if needed |
| Student 3 | EuroBERT consortium, EuroBERT-210m | Apache-2.0 | Conditional on the earlier arms and budget |
| Optional | Google, Gemma 3 270M | Gemma Terms of Use | Deferred, separately licensed |
| Reference | Meta, XLM-RoBERTa base | MIT | Reference only |

[Shipping model card](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2/blob/828765652b05bd439c9789d2a6d093db1caa1443/README.md) · [Shipping weights licence](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2/blob/828765652b05bd439c9789d2a6d093db1caa1443/LICENSE) · [mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small) · [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base) · [EuroBERT](https://huggingface.co/EuroBERT/EuroBERT-210m) · [Gemma terms](https://ai.google.dev/gemma/terms) · [XLM-RoBERTa](https://huggingface.co/FacebookAI/xlm-roberta-base)

OpenMDW-1.1 grants use of the model materials and imposes no obligations on
their outputs. This experiment transfers teacher logits into the student loss.
For any later distribution or availability, carry forward the applicable
Llama 3.2 terms. Section 1(b)(i) specifies the Llama prefix for models trained
using Llama materials or their outputs and made available. The teacher card
also identifies the Built with Llama attribution. The research PR contains
source and aggregate evidence. [OpenMDW-1.1](https://openmdw.ai/license/1-1/) ·
[Llama 3.2 Community License, §1(b)(i)](https://www.llama.com/llama3_2/license/)

The original data ledger covers approved catalog metadata (record-level CC BY
4.0, CC BY-SA 4.0, CC0 1.0, or Taiwan OGL 1.0), Taiwan open-data metadata
(Taiwan OGL 1.0), Data.gov (CC0 1.0 or U.S. federal public domain), Wikidata
(CC0 1.0), DRCD train (CC BY-SA 3.0, Delta Research Center, Taiwan), and SQuAD
1.1 train (CC BY-SA 4.0, Stanford). The #10 bundle manifest records per-source
versions, credits, SHA-256 hashes, counts and the published-data restrictions.
The group bytes and manifest digest are pinned in the recipe.
[Data preparation and licence ledger](https://github.com/ThreeMonth03/depositarAI-research/pull/11)

## Reproduction

The source preparation and provenance tools are in
[`archive/13`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/13/reranker).
