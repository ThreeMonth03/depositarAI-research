# Catalog reranker model card

The planned reranker adapts NVIDIA's `llama-nemotron-rerank-1b-v2` to
catalog search in Traditional Chinese, English and mixed-language queries.
Training and evaluation are pending.

## Supervision

The first catalog review confirmed zero false negatives among 87 sampled
hard negatives. Both judges agreed that 73 were partially relevant, and
arbitration resolved two more as partially relevant. Public-corpus mined
negatives have their own blind review. A partially relevant passage can
match the topic while missing a query constraint.

Every mined hard negative, including partially relevant passages, supplies
ordering supervision only. The pairwise loss in `training.toml` ranks the
group's positive above its mined hard negatives. A listwise objective must
preserve the same within-group ordering. Mined hard negatives have zero
weight in any absolute relevance or binary logit loss.
