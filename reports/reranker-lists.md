# Reranker and graded lists

**Stopped before any training.** Two blind judges agreed on too few of the pairs that the teacher
and the reranker order differently. The product keeps its reranker.
[Issue 51](https://github.com/ThreeMonth03/depositarAI-research/issues/51) has the rules. They were
written before the first grade. Two became stricter later, before the full lists were scored.

## Question

Can the small reranker of the product,
[llama-nemotron-rerank-1b-v2](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2), learn to
order search results like a larger model? This **teacher**, Gemma 4 26B, had ordered the results of
our development questions better: +0.03 nDCG@10, 95% interval 0.01 to 0.06. nDCG@10 is 1 if the best
records come first.

## Method

1. **Search texts.** The teacher reads the description of a public record and writes what somebody
   with this need would type, as in InPars and Promptagator. Rules and a second question refuse bad
   texts.
2. **Lists.** Each has the first 20 records of BM25 and our embedding model r07, joined by reciprocal
   rank fusion, in the language of the text.
3. **Grades.** The teacher grades each record alone with 0, 1 or 2, similar to UMBRELA. It sees only
   what the reranker can read.
4. **Training, planned.** RankNet over whole lists with the weights of LambdaRank, LoRA, and
   gradients in parts as in GradCache.

## Numbers

| Step | Result |
| --- | --- |
| Records | 71,439: 48,066 in Chinese, 23,373 in English |
| Search texts | 1,995 drafts, 1,500 accepted. 6 left out later, too close to a text for choosing or testing |
| Compared with our own questions | none too close |
| Lists | 1,494: 1,374 for training, 60 for choosing, 60 for testing |
| Grades | 28,970: 13,722 × 0, 7,589 × 1, 7,659 × 2 |
| nDCG@10 of the untrained reranker | 0.929 on the training lists, by these grades |
| Time | teacher 7.7 hours, reranker 52 minutes on a GTX 1080 Ti |

| Stop rule | Needed | Result |
| --- | --- | --- |
| Ordering loss, plain and weighted | at least 0.05 | 0.442 and 0.253 |
| Lists where the grades change the first ten | 60 for each language | 485 Chinese, 381 English |
| Replies without a grade | at most 1% | 0 |
| Pairs where both judges prefer the same record | at least 60 of 120 | **49, failed** |
| Of these, the teacher's choice | at least 60%, and more than chance | 39 (80%) |

## The 120 pairs

The judges, a Claude and a Codex model, saw the search text and two records in random order.

| Grades | Language | Pairs | Both prefer the same | It is the teacher's | "Same" by one / both |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 and 0 | Chinese | 10 | 5 | 5 | 4 / 1 |
| | English | 1 | 1 | 1 | 0 / 0 |
| 2 and 1 | Chinese | 25 | 12 | 10 | 10 / 3 |
| | English | 15 | 8 | 5 | 4 / 2 |
| 1 and 0 | Chinese | 25 | 10 | 9 | 7 / 8 |
| | English | 44 | 13 | 9 | 15 / 16 |
| **Together** | | **120** | **49** | **39** | **40 / 30** |

## Why there is no second try

The teacher is mostly right where the order matters, but often it doesn't matter. A plan with only
the clearest errors, a 2 below a 0, wouldn't help either:

- The judges decided 6 of 11 such pairs, too few to show a difference.
- Only 35 English training lists have such an error.
- Correcting all of them would add about 0.013 nDCG@10.

## What this can't show

- **That lists can't teach a reranker.** No model was trained, and the training program never ran on a
  graphics card.
- **What people prefer.** One model wrote and graded, and both judges are models.
- **Results in two languages.** Each list has one language. The product mixes them.

## What could come next

- Judge about 100 disputed pairs before grading everything.
- Search for lists that are harder for the reranker.
- Compare two records side by side, and train only with clear differences.

## Code and data

- The code is at the tag [`archive/51`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/51/reranker).
- Its [release](https://github.com/ThreeMonth03/depositarAI-research/releases/tag/archive/51) has the
  search texts, record IDs, grades and verdicts. The [data card](reranker-lists-data.md) explains them.

## References

- Bonifacio et al., [InPars](https://arxiv.org/abs/2202.05144)
- Dai et al., [Promptagator](https://arxiv.org/abs/2209.11755)
- Cormack et al., [Reciprocal rank fusion](https://doi.org/10.1145/1571941.1572114)
- Upadhyay et al., [UMBRELA](https://arxiv.org/abs/2406.06519)
- Burges, [From RankNet to LambdaRank to LambdaMART](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/)
- Hu et al., [LoRA](https://arxiv.org/abs/2106.09685)
- Gao et al., [GradCache](https://arxiv.org/abs/2101.06983)
