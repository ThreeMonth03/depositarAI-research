# Phase 2 最終報告

C1 是以公開目錄配對微調的 EmbeddingGemma 2（270M）第一輪 checkpoint。A 是現成的 EmbeddingGemma 2。產品採用為選項，須先通過端到端驗收。

## Correction, 2026-12-22

| Question | Answer |
| --- | --- |
| What chose the model? | nDCG@10 on the #499 dev set |
| What reported the gain? | The same metric on the same dev set: +5.65 points |
| Was there a final check on other questions? | Yes, on 75 held-out turns, but with anchor@10. C1 and the base tied, 67 to 67. |

What this result can't show ([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)):

- **Whether the gain disappeared on new questions.** The held-out check used
  another metric. Anchor@10 only asks if one known dataset is in the top ten.
  With 75 turns, its interval runs from −4 to +4 turns. The tie neither confirms
  nor refutes the gain in nDCG@10.
- **A gain for users.** The product mixes vector search with keyword search and
  then reranks the results. Nobody measured C1 there for this report.

With whole families of questions resampled instead of single turns, the dev gain
is +5.65 [+0.35, +11.26]. The [Phase 2b correction](phase-2b.md#correction-2026-12-22)
lists the other limits. Language models wrote the questions and graded the
results. No person has graded anything.

The section on the held-out set now gives counts instead of percentages, as
[CONTRIBUTING.md](../CONTRIBUTING.md) asks. The mean recall@20 was removed.

The code of this study is at the tag [`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round).

## 訓練配方與開發集

Phase 2 的 B-v4 使用 SGD、學習率 1e-5 與批次 4，開發集未達停止門檻。Phase 2b 沿用同一批 9,030 對資料，改用 AdamW、峰值學習率 2e-5、warmup 和 GradCache 有效批次 64，通過門檻。整套配方是影響原結論的混雜因子。公開檢索資料的重疊探測結果仍無定論。[Phase 2](phase-2.md) · [Phase 2b](phase-2b.md)

擴池後，C1 相對 A 的開發集純向量結果為 nDCG@10 **+5.65** [+1.33, +10.28]、anchor@10 **+3.30** [0, +7.69]、recall@50 **+1.61** [−1.85, +5.22] 個百分點。方括號為 95% 配對 bootstrap 區間。[Phase 2b](phase-2b.md)

## 預先登記與保留集（AC-3）

協調者在保留集執行前指定 C1 為主要候選，並登記通過條件為 C1 的純向量 anchor@10 持平或優於 A。C1 的開發集 nDCG@10 與 anchor@10 均高於 C2，第二輪亦有可能過度擬合。C2 僅供報告，C1 仍是後續驗收的候選。[預先登記](https://github.com/ThreeMonth03/depositarAI-research/issues/1#issuecomment-7636684649)

協調者的彙總結果含 75 個有效 anchor 輪次。C1 與 A 的 anchor@10 均為 **67/75**，差值 **0** 輪 [−4, +4]，達到 AC-3 的持平條件。開發集的 +3.30 點在保留集未獲確認。區間同樣以 95% 配對 bootstrap 計算。保留集只公布計數，因此不列 recall@20 的平均值。[協調者結果](https://github.com/ThreeMonth03/depositarAI-research/issues/1#issuecomment-7637047921)

## CPU 相容性與成本（AC-4）

沿用 PR #690 的公開目錄固定樣本。以種子 499 抽取目錄段落位置，取前 200 段，套用相同的標題與正文提示。以釘選的 Ollama 0.40.21 CPU runtime 每批最多 16 段嵌入 C1 Q8_0，逐段與 C1 FP32 向量計算 cosine。最低值 **0.999335**，中位數 0.999640，通過最低值 0.999 的門檻。[產品 PR #690](https://github.com/ThreeMonth03/depositarAI/pull/690)

CPU 查詢重跑沿用 #688 的 llama.cpp b12532（`08c252e22`）、8 執行緒、nice +10、mean pooling 與每 slot 2,048 tokens。A 與 C1 均為 Q8_0。以第一條查詢預熱，再依相同順序逐筆送出 109 條開發集查詢。延遲包含 tokenization 和本機 HTTP，分位數採 nearest rank。峰值 RSS 取單一 llama-server 行程的 `VmHWM`。查詢階段的峰值來自這次重跑。完整樣本峰值沿用 #688 的量測方式，涵蓋查詢及 2,000 段公開目錄。A 的完整樣本峰值取自 #688 原始量測，C1 以同一套流程重跑。[產品 #688](https://github.com/ThreeMonth03/depositarAI/issues/688)

| Q8_0 | 查詢 p50（ms） | 查詢 p95（ms） | 查詢峰值 RSS（MiB） | 完整樣本峰值 RSS（MiB） |
| --- | ---: | ---: | ---: | ---: |
| A | 72.5 | 111.1 | 463.4 | 644.8 |
| C1 | 73.5 | 106.1 | 463.3 | 644.0 |

冷建時間沿用產品在同一 270M 架構量得的 **7 小時 05 分**（原始紀錄為 7 小時 05 分 51 秒）。C1 只更換權重，架構維持一致。[產品 PR #690](https://github.com/ThreeMonth03/depositarAI/pull/690)

## 建議（AC-5）

保留 A 作為預設，C1 可列為產品採用選項。若評估切換，須以產品的混合搜尋與 reranker 做端到端驗收。產品 #688 的 EmbeddingGemma 2 對 Granite 在純向量排名約增加 19 個 anchor@10 百分點，端到端 anchor@10 在開發集為 94/95 持平，在保留集為 66/75 持平。C1 的開發集向量增益仍需要產品驗收確認。[產品 #688](https://github.com/ThreeMonth03/depositarAI/issues/688) · [端到端結果](https://github.com/ThreeMonth03/depositarAI/issues/688#issuecomment-7635537903)

## References

- EmbeddingGemma 2: Schechter Vera et al., [EmbeddingGemma 2: Unified and Efficient Multimodal Representations](https://arxiv.org/abs/2610.37364)
- GradCache: Gao et al., [Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup](https://arxiv.org/abs/2101.06983)
- AdamW: Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
- nDCG with exponential gain: Järvelin and Kekäläinen, [Cumulated gain-based evaluation of IR techniques](https://doi.org/10.1145/582415.582418); Burges et al., [Learning to rank using gradient descent](https://doi.org/10.1145/1102351.1102363)
- Bootstrap interval: Efron and Tibshirani, [Bootstrap Methods for Standard Errors, Confidence Intervals, and Other Measures of Statistical Accuracy](https://doi.org/10.1214/ss/1177013815)
