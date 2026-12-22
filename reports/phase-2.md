# Phase 2 向量檢索比較

## Correction, 2026-12-22

| Question | Answer |
| --- | --- |
| What chose the model? | Nothing. All four checkpoints missed the target. |
| What reported the gain? | nDCG@10 on 103 graded turns of the #499 dev set |
| Was there a final check on other questions? | No |

What this result can't show ([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)):

- **That fine-tuning doesn't help, or that the two data sets are equal.** Both
  were trained with one weak recipe. The decision to stop was withdrawn 29
  minutes later, and [Phase 2b](phase-2b.md) then tried one new recipe on B.
  [Comment in #1](https://github.com/ThreeMonth03/depositarAI-research/issues/1#issuecomment-7633096378)
- **Exact intervals.** The table resamples single turns, but the 103 turns come
  from only 31 families, groups of questions with the same intent. With whole
  families resampled, nDCG@10 changes by +1.02 [−1.14, +3.17] for B1 and +0.98
  [−1.22, +3.41] for B2. The R arms weren't recomputed.
- **Recall of all relevant datasets.** For the base and the B arms, 53% to 57%
  of the results at ranks 11 to 20 and 87% to 88% at ranks 21 to 50 were never
  graded. Recall at 20 and 50 is the recall of the relevant results that are
  known.

Language models wrote the questions and graded the results. No person has
graded anything.

The table of slices no longer shows the two slices with a single question. Results
for single questions don't belong in this repository.

The code of this study is at the tag [`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round).

## 訓練與評測

A 是產品 #688 選出的現成 EmbeddingGemma 2，使用產品 PR #690 釘選的 Q8_0 權重與提示。[產品評比](https://github.com/ThreeMonth03/depositarAI/issues/688) · [權重與提示](https://github.com/ThreeMonth03/depositarAI/pull/690)

B-v4 使用以開放資料入口網站為主的 9,030 對。R-r1 使用 MIRACL、DRCD、NQ、HotpotQA、FEVER 和 SQuAD 的 8,996 對。r1 與開發集、協調者保留集的重疊過濾各移除 0 對，最新 100 筆鏡像過濾移除 4 對。[Arm B 資料](phase-1-arm-b.md) · [Arm R 資料](phase-1-arm-r.md) · [協調者過濾與抽查](https://github.com/ThreeMonth03/depositarAI-research/issues/1#issuecomment-7627419313)

B 與 R 以相同基底做兩輪 FP32 訓練，batch 4、SGD 學習率 0.00001，使用 in-batch 與資料所附的困難負例。B1、B2 和 R1、R2 分別是各組第 1、2 輪 checkpoint 的 Q8_0 轉檔。B-v3 用於流程驗證，正式 B 結果均使用 v4。

| 訓練組別 | 訓練集 SHA-256 | 固定探測批次 loss |
| --- | --- | --- |
| B-v4 | `880d2c2f20759331302eac5d980ebc85095b083856a436496325d6f54e1ee3fe` | 0.1600 → 0.0505 → 0.0368 |
| R-r1 | `ab8c5b6f28e7756faaf501815e1aa1da90fc5cd6545a830811ab335d9e83ce38` | 0.3905 → 0.3465 → 0.3344 |

| Checkpoint | FP32 權重 SHA-256 |
| --- | --- |
| B1 | `b25841b86af795e4678c615685be32f504afe04ac2fbf50fb753110c6edaf796` |
| B2 | `1b007084c517fcaf7870eb44a63df4f24aaaab8366c2a5eeac7ecaffe418ad52` |
| R1 | `e7da319f5c9c2c4f55ac7331c747d116635f7593d7e14fa5ab2c47d4fa1d981b` |
| R2 | `ed260016398251966b6abfa9b9d32d7c0f907ac08e3c581032b42a3e3c2d5a79` |

沿用 #688 的純向量排序。在固定的 #499 開發集 109 輪上搜尋全目錄，每個資料集取最高的分段 cosine。以 64 段檢查 Q8_0 GPU／CPU 向量，A、B1、B2、R1、R2 的最低 cosine 依序為 0.999848、0.999627、0.999709、0.999711、0.999752。

## 雙盲擴池

B-v4 評測沿用 832 筆經確認的既有判定，包含 6 筆不可判定與 19 筆相關，再針對 B1、B2 新增的 11、8 組前十名配對雙盲評分，19 組均為 0 級。R 評測以這份擴池結果為起點。兩位獨立盲評只看尚未判定的前十名配對，89 組均一致判為 0 級，分歧為零。

| 本次擴池新增 | A | B1 | B2 | R1 | R2 | 去重後合計 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B-v4 評測 | 0 | 11 | 8 | — | — | 19 |
| R 評測 | 0 | 0 | 0 | 51 | 71 | 89 |

全體分數依序為 anchor@10／nDCG@10／recall@20／recall@50，以百分比計。兩次擴池前後分數均相同。下表的擴池前使用 B-v4 擴池後的判定，擴池後使用五組共用的最終判定。

| 組別 | 擴池前 | 擴池後 |
| --- | ---: | ---: |
| A | 90.11/75.92/88.51/93.11 | 90.11/75.92/88.51/93.11 |
| B1 | 90.11/76.94/88.26/93.54 | 90.11/76.94/88.26/93.54 |
| B2 | 90.11/76.90/89.72/93.49 | 90.11/76.90/89.72/93.49 |
| R1 | 90.11/76.57/88.21/92.95 | 90.11/76.57/88.21/92.95 |
| R2 | 89.01/76.69/88.50/93.92 | 89.01/76.69/88.50/93.92 |

## 擴池後的比較

每格為候選減參照的百分點差與 95% 配對 bootstrap 區間。以開發集查詢輪次為單位，固定種子 499，配對重抽 10,000 次。

| 比較 | Anchor@10 | nDCG@10 | Recall@20 | Recall@50 |
| --- | ---: | ---: | ---: | ---: |
| B1 − A | 0.00 [−3.30, +3.30] | +1.02 [−1.22, +3.12] | −0.25 [−2.29, +1.78] | +0.43 [−1.61, +3.03] |
| B2 − A | 0.00 [−3.30, +3.30] | +0.98 [−1.26, +3.21] | +1.21 [−1.24, +4.10] | +0.38 [−1.61, +2.87] |
| R1 − A | 0.00 [0.00, 0.00] | +0.65 [−0.49, +1.98] | −0.29 [−1.84, +1.06] | −0.16 [−0.97, +0.49] |
| R2 − A | −1.10 [−3.30, 0.00] | +0.77 [−0.44, +2.18] | 0.00 [−1.09, +1.29] | +0.81 [−0.65, +3.07] |
| R1 − B1 | 0.00 [−3.30, +3.30] | −0.37 [−2.46, +1.93] | −0.05 [−1.60, +1.41] | −0.60 [−3.13, +1.29] |
| R2 − B2 | −1.10 [−4.40, +2.20] | −0.21 [−2.57, +2.20] | −1.21 [−4.05, +1.13] | +0.43 [−0.17, +1.46] |

兩組同輪比較的 nDCG@10 區間都跨越零，開發集結果不足以判定哪一組訓練資料的效果較好。

## 子集檢查

有效輪數及分數依序為 anchor@10／nDCG@10／recall@20／recall@50。

| 子集 | 有效輪數 | A | B1 | B2 | R1 | R2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全部 | 91/103/103/103 | 90.11/75.92/88.51/93.11 | 90.11/76.94/88.26/93.54 | 90.11/76.90/89.72/93.49 | 90.11/76.57/88.21/92.95 | 89.01/76.69/88.50/93.92 |
| 簡單 | 23/24/24/24 | 100.00/89.33/93.67/98.08 | 100.00/89.10/94.22/99.02 | 100.00/88.99/94.46/99.02 | 100.00/88.40/94.12/98.77 | 100.00/88.88/93.42/98.77 |
| 中等 | 33/39/39/39 | 93.94/76.13/94.05/98.58 | 96.97/79.53/92.20/96.15 | 96.97/79.11/93.34/96.44 | 93.94/77.59/93.00/97.72 | 90.91/76.97/92.91/97.72 |
| 困難 | 35/40/40/40 | 80.00/67.66/80.00/84.79 | 77.14/67.12/80.83/87.71 | 77.14/67.49/83.33/87.29 | 80.00/68.48/80.00/84.79 | 80.00/69.10/81.25/87.29 |
| 中文 | 80/89/89/89 | 88.75/76.32/88.01/92.68 | 88.75/77.26/88.10/93.56 | 88.75/77.16/89.41/93.49 | 88.75/76.35/88.04/92.87 | 88.75/76.72/88.38/93.99 |
| 中外語混寫 | 4/5/5/5 | 100.00/70.34/83.33/88.33 | 100.00/69.34/83.33/88.33 | 100.00/71.20/83.33/88.33 | 100.00/70.10/83.33/88.33 | 75.00/65.75/83.33/88.33 |
| 英文／拉丁字母 | 7/9/9/9 | 100.00/75.04/96.30/100.00 | 100.00/77.99/92.59/96.30 | 100.00/77.50/96.30/96.30 | 100.00/82.32/92.59/96.30 | 100.00/82.44/92.59/96.30 |
| 跨語合計 | 2/2/2/2 | 100.00/66.31/100.00/100.00 | 100.00/66.31/75.00/75.00 | 100.00/66.31/75.00/75.00 | 100.00/66.31/75.00/100.00 | 100.00/66.31/100.00/100.00 |
| 最新 100 筆 | 5/7/7/7 | 80.00/49.49/85.71/85.71 | 80.00/52.45/71.43/100.00 | 80.00/46.85/71.43/85.71 | 80.00/47.62/85.71/85.71 | 80.00/49.23/85.71/85.71 |

跨語子集只有兩個查詢輪次，英查中、中查英各一輪。兩輪不足以對跨語能力下結論。B1、B2 的 recall@50 均為 75%，R1、R2 與 A 均為 100%。R1 的 recall@20 為 75%，R2 與 A 均為 100%。

最新 100 筆檢查使用全目錄原順位計分，涵蓋 5 個有效 anchor 輪次、7 個有效相關性輪次。B-v4 的訓練正負例與這 100 筆的資料集 ID 交集為零。R1、R2 的 recall@20 與 recall@50 都與 A 相同（85.71%），nDCG@10 各低 1.87 與 0.26 點。B1 的 recall@50 為 100%，B2 為 85.71%，兩輪的 recall@20 都是 71.43%。

## 重現

在研究 GPU 的私有工作目錄中，每組執行一次訓練與編碼入口。B 使用 v4 設定，R 使用 r1 設定。每組產出兩份 FP32 checkpoint、兩份 Q8_0 權重和各自的目錄向量。[執行入口](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/scripts/run-embedding-arm.sh) · [v4 設定](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/phase2.toml) · [r1 設定](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/phase2-r1.toml)

產品 CPU 產生各 checkpoint 的查詢向量後，以 `python -m embedding.evaluate "$WORK" rank "$BAKEOFF" R1 R2` 產生排序。將上輪合併判定作為 `evaluation.jsonl`，並在 `embedding.pool` 的 `packet` 與 `compare` 加上 `--arms A B1 B2 R1 R2`。兩位盲評完成並確認一致後，`compare` 加上 `--paired B1 R1 --paired B2 R2` 取得同輪區間。

## 停止規則與決策

候選相對 A 必須在 anchor@10 或 nDCG@10 提升至少 3 個百分點，且 recall@50 持平或上升。B1、B2 的 nDCG@10 分別增加 1.02、0.98 點。R1、R2 分別增加 0.65、0.77 點，R1 的 recall@50 下降 0.16 點，R2 的 anchor@10 下降 1.10 點。保留集成效驗證由通過門檻的候選觸發，本輪未觸發。

下一輪需要新的評測或訓練證據，例如更大且更難的開發集、更多跨語及新資料集題目，或有人工相關性判定的本目錄真實搜尋查詢。

四個 checkpoint 均未達停止規則門檻。**停止微調，產品維持現成 EmbeddingGemma 2。** [產品 #688](https://github.com/ThreeMonth03/depositarAI/issues/688)

## References

- EmbeddingGemma 2: Schechter Vera et al., [EmbeddingGemma 2: Unified and Efficient Multimodal Representations](https://arxiv.org/abs/2610.37364)
- Contrastive loss (InfoNCE): van den Oord et al., [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748)
- nDCG with exponential gain: Järvelin and Kekäläinen, [Cumulated gain-based evaluation of IR techniques](https://doi.org/10.1145/582415.582418); Burges et al., [Learning to rank using gradient descent](https://doi.org/10.1145/1102351.1102363)
- Bootstrap interval: Efron and Tibshirani, [Bootstrap Methods for Standard Errors, Confidence Intervals, and Other Measures of Statistical Accuracy](https://doi.org/10.1214/ss/1177013815)
