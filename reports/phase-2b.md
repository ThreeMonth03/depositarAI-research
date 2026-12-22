# Phase 2b 向量檢索研究

Phase 2 重啟後，以公開切分探測 Arm R 來源可能的訓練重疊，再用原本的 B-v4 檢查更大的批次與新版訓練配方。[Issue #1](https://github.com/ThreeMonth03/depositarAI-research/issues/1) · [Phase 2](phase-2.md)

## Correction, 2026-12-22

| Question | Answer |
| --- | --- |
| What chose the model? | nDCG@10 on the #499 dev set: C1 with 81.45, C2 with 81.09 |
| What reported the gain? | The same metric on the same dev set: +5.65 points |
| Was there a final check on other questions? | Only with another metric. See the [final report](phase-2-final.md). |

What this result can't show ([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)):

- **The size of the gain on new questions.** The same questions chose the
  checkpoint and reported its gain. This recipe was also the second try, after
  the first had missed its target on these questions. Both create a risk that
  the gain is too high. They don't prove that it is.
- **Which part of the recipe helped.** Optimizer, learning rate, batch size and
  schedule changed together. No setting was searched.
- **That our own data is the reason.** The ready-made data of Arm R never got
  this recipe.
- **That the base model hasn't seen B.** Section A asks this only for R. But 867
  of the 1,046 Mr. TyDi queries in B-v4 are also in the training set of MIRACL,
  one of the suspected sources. 211 queries of B-v4 are also in R.
- **Exact intervals.** The table resamples single turns. With whole families of
  questions resampled (31 families), nDCG@10 changes by +5.65 [+0.35, +11.26]
  for C1 and +5.29 [+0.39, +10.70] for C2. The lead over the base remains, but
  only just.
- **Recall of all relevant datasets.** Most results below rank 10 were never
  graded, 85% to 88% of those at ranks 21 to 50. Recall at 20 and 50 is the
  recall of the relevant results that are known.

Language models wrote the questions and graded the results. No person has
graded anything.

The code of this study is at the tag [`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round).

## A．公開來源的訓練重疊探測

Issue 留言所引的 Gecko 資料集線索來自第一代 EmbeddingGemma。第二代報告描述 Gemini Embedding 2 蒸餾與學術問答微調，未列出 NQ、HotpotQA、FEVER、MIRACL、DRCD 或 SQuAD 的使用情形。因此，Arm R 的實驗無法單靠文獻判定哪些成對範例已出現在 A 的訓練資料中。[EmbeddingGemma 第一代](https://arxiv.org/html/2509.20354v3) · [Gecko §3.3](https://arxiv.org/html/2403.20327v1) · [EmbeddingGemma 2 §2.4](https://arxiv.org/html/2610.37364v1#S2.SS4)

以本機 Granite Embedding Multilingual R2 97M 作為陽性對照。IBM 的 R1 清單列出 NQ、HotpotQA、FEVER、MIRACL 與 SQuAD 2.0。英語 R2 報告確認重用了英語 R1 資料，並將 NQ、HotpotQA 和 FEVER 列為非零樣本評估。多語 R2 沿用英語 R2 資料並使用 MIRACL 語料產製合成問答。97M 的逐題、逐語標註使用情形仍未知。[R1 清單](https://www.ibm.com/docs/en/watsonx/saas?topic=models-granite-278m-multilingual-embedding-model-card) · [英語 R2](https://arxiv.org/html/2508.21085v1) · [多語 R2](https://arxiv.org/html/2605.13521v1)

每個來源以固定種子 499 從官方 train 和 dev／test 各抽 300 題，移除訓練端與 heldout 正規化後相同的題目。每題取一個可用正例，匯合兩邊所選的正例形成同一個候選語料索引。每題以同一套字元 trigram BM25 規則從此索引選 19 筆干擾文件，排除已知正例、同文章或同標題段落與重複文本。段落保留前 1,400 字元。DRCD、SQuAD 另排除含已知答案的干擾文件，並要求正例截斷後仍含答案。SQuAD 兩個切分各有一題因截斷排除。MIRACL 中文保留 Phase 1 的 OpenCC 轉換，同一規則用於兩個切分。[探測設定](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/split_probe.toml)

兩個模型在 CPU 使用相同的候選，依 cosine 排序。A 使用 Phase 2 釘選的 Q8_0 與產品提示，Granite 使用釘選權重、FP32、CLS pooling 及原生無提示格式。下表以百分比列 train／heldout，差值為 train − heldout 的百分點。兩邊分別以查詢為單位重抽 10,000 次，提供條件於這次候選抽樣的 95% bootstrap 區間。表中的 recall@1 只針對指定的單一正例，區間也未校正多重比較或同文章查詢的相關性。

| 來源 | 模型 | train／heldout | Recall@1 | Recall@1 差值 [95%] | MRR@10 | MRR@10 差值 [95%] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NQ | A | 300/300 | 100.00 / 99.33 | +0.67 [0.00, +1.67] | 100.00 / 99.67 | +0.33 [0.00, +0.83] |
| NQ | granite | 300/300 | 98.33 / 97.67 | +0.67 [-1.67, +3.00] | 99.05 / 98.73 | +0.31 [-0.95, +1.60] |
| HotpotQA | A | 300/300 | 98.00 / 95.33 | +2.67 [0.00, +5.67] | 98.83 / 97.23 | +1.61 [-0.06, +3.38] |
| HotpotQA | granite | 300/300 | 89.00 / 88.33 | +0.67 [-4.33, +6.00] | 93.07 / 91.92 | +1.15 [-2.20, +4.79] |
| FEVER | A | 300/300 | 98.33 / 98.00 | +0.33 [-1.67, +2.67] | 98.99 / 98.60 | +0.39 [-1.01, +1.85] |
| FEVER | granite | 300/300 | 98.67 / 96.33 | +2.33 [0.00, +5.00] | 99.25 / 97.30 | +1.95 [+0.28, +3.82] |
| MIRACL zh | A | 300/300 | 98.00 / 97.33 | +0.67 [-1.67, +3.00] | 99.00 / 98.61 | +0.39 [-0.83, +1.67] |
| MIRACL zh | granite | 300/300 | 98.33 / 94.33 | +4.00 [+1.00, +7.00] | 99.17 / 96.97 | +2.19 [+0.64, +3.83] |
| MIRACL ja | A | 300/300 | 99.67 / 98.00 | +1.67 [0.00, +3.33] | 99.83 / 98.94 | +0.89 [0.00, +1.83] |
| MIRACL ja | granite | 300/300 | 98.00 / 97.33 | +0.67 [-1.67, +3.00] | 98.89 / 98.56 | +0.33 [-1.06, +1.67] |
| MIRACL en | A | 300/300 | 99.33 / 98.67 | +0.67 [-1.00, +2.33] | 99.61 / 99.33 | +0.28 [-0.56, +1.17] |
| MIRACL en | granite | 300/300 | 98.67 / 98.33 | +0.33 [-1.67, +2.33] | 99.22 / 99.17 | +0.06 [-1.00, +1.11] |
| DRCD | A | 300/300 | 92.33 / 92.67 | -0.33 [-4.67, +3.67] | 95.57 / 95.64 | -0.08 [-2.64, +2.46] |
| DRCD | granite | 300/300 | 89.33 / 88.33 | +1.00 [-4.00, +6.00] | 93.32 / 93.06 | +0.26 [-2.92, +3.39] |
| SQuAD 1.1 | A | 299/299 | 95.65 / 94.65 | +1.00 [-2.34, +4.35] | 97.24 / 96.61 | +0.63 [-1.59, +2.90] |
| SQuAD 1.1 | granite | 299/299 | 92.64 / 92.98 | -0.33 [-4.35, +3.68] | 95.36 / 95.99 | -0.63 [-3.19, +1.93] |

公開輸入雜湊清冊的 SHA-256 為 `01a6a8d2b23bfa23cea6d8ea2ce378738b3a17406d97337a73f72cda602e344d`。
清冊以公開檔名和 SHA-256 建立，排序後序列化為無空白 JSON 物件再雜湊。
採用的設定 SHA-256 為 `91e360a3ffa8e604975a9bb4a5452a60f11364d942d333d47c5b3dc3cc1b7f28`。報告對 DRCD 的描述依實際文章重疊數更正，抽樣與計分參數一致。
A 與 Granite 權重 SHA-256 分別為 `2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135` 與 `f3ea88b230492811046145513710e76b4cc8c2ad49e8708da0e7247e548903be`。

NQ 的 BEIR train 和 test 使用不同的原始語料發行版與正例標註流程。本探測將兩個版本抽得的段落合成同一索引，原本的來源差異仍在。HotpotQA 的 dev 只含 hard，train 也有 easy 和 medium。FEVER 的 dev 將 claim 標籤平衡，train 未平衡。這三列的差值只描述切分表現。DRCD 的兩個切分無重複段落，但共享 292 個文章標題。SQuAD 的兩個切分不共享文章。兩套資料的文章和主題組成均可能影響差值。MIRACL 英文和日文對齊 Mr. TyDi 的 train／dev，中文使用同一標註流程的新問題。[BEIR NQ](https://github.com/beir-cellar/beir/issues/108) · [HotpotQA](https://aclanthology.org/D18-1259/) · [FEVER](https://aclanthology.org/N18-1074/) · [MIRACL](https://aclanthology.org/2023.tacl-1.63/) · [DRCD](https://arxiv.org/abs/1806.00920) · [SQuAD](https://aclanthology.org/D16-1264/)

A 的八個來源，兩項差值區間皆包含零。Granite 在 MIRACL 中文的 recall@1 與 MRR@10 分別高 4.00 與 2.19 點，兩個區間都高於零。A 在同一切分的差值為 0.67 與 0.39 點。Granite 在 FEVER 的 MRR@10 也高 1.95 點，但 FEVER 的標籤比例有切分差異。

**此探測無法判定 A 是否曾用 Arm R 的來源訓練。** 多數來源在兩邊的 recall@1 接近滿分，20 候選設計能觀察到的提升有限。公開 dev／test 也可能曾出現在模型或蒸餾教師的資料中。Arm R 的重疊仍有可能，Phase 2 的 R 結果無法把訓練重疊的影響與配方效果區分開。

## B．B-v4 配方檢查

B1／B2（Phase 2）與 C1／C2（Phase 2b）使用同一組 9,030 對 B-v4 資料及同一 FP32 基底，各訓練兩輪。B1／B2 使用 SGD、學習率 0.00001 和批次 4。C1／C2 使用 AdamW（weight decay 0.01）、峰值學習率 0.00002、15 步 warmup（284 步的 5% 向上取整）及線性衰減。GradCache 以微批次 4 運算，對同一更新的完整有效批次 64 計算對比 loss，保留跨微批次的 in-batch 負例。每輪末批為 6 對。兩組皆保留原礦採負例、48／192 tokens 限制與 logit scale 20。這個對照衡量整套配方的差異，個別超參數的效果仍未知。[SGD 設定](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/phase2.toml) · [AdamW 設定](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/phase2b.toml)

固定 probe 從訓練資料抽取 64 個 4 對批次，兩組以相同種子取樣並在訓練前及每輪後計算。Phase 2b 兩輪的每輪訓練 loss 分別為 0.11114、0.02306，以 11 GB GTX 1080 Ti 的 FP32 跑完，每輪約 17 分鐘，峰值保留 6,674 MiB。

| 固定訓練 probe loss | 起始 | 第 1 輪 | 第 2 輪 |
| --- | ---: | ---: | ---: |
| SGD（B1／B2） | 0.16003 | 0.05052 | 0.03681 |
| AdamW／GradCache（C1／C2） | 0.16003 | 0.01004 | 0.00185 |

基底 FP32 SHA-256 為 `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79`。
B-v4 SHA-256 為 `880d2c2f20759331302eac5d980ebc85095b083856a436496325d6f54e1ee3fe`。
AdamW 設定 SHA-256 為 `b7b06c38fbbb7977c156f690f9ed6b716853de95369b53f2ae4a17f95219e938`。
訓練及探測使用的原始碼版本為 `5b0939d`。

| Checkpoint | FP32 SHA-256 | Q8_0 SHA-256 |
| --- | --- | --- |
| C1 | `ef147044a9e14ba906f2fd21e09860b5edce469825f3adc9b545474565d6b1bc` | `6d0616c670b26201d9657267222a52a4abb09bad03f2c83d7e1ee080b84431f9` |
| C2 | `3536d94020f00e92fe7078d0851040fed4b326ba84f12800f393d6efed389a29` | `90b2a88fc552ee437da29b828258569c84c9c3327e78b99eecb2ffc51d37b1c4` |

### 共用擴池與配對結果

沿用 Phase 2 固定的 109 輪開發集與純向量排序，全目錄每個資料集取最高分段 cosine。兩輪 checkpoint 各轉 Q8_0。研究 GPU 訓練 B-v4 並編碼公開目錄，產品 CPU 編碼開發查詢。以 64 段目錄向量檢查 Q8_0 的 CPU／GPU 一致性，C1、C2 的最低 cosine 分別為 0.999528、0.999542。

從 Phase 2 的最終共用判定出發，兩個獨立的模型盲評工作階段評估各組前十名中尚未判定的配對。C1 出現 261 組新配對，C2 出現 270 組，去重後共 307 組。A、B1、B2 的前十名已涵蓋於原池。兩筆分歧採用協調者原始裁定，最終共有 302 筆 0 級、1 筆 1 級、4 筆不可判定。五組以同一份擴池後的判定重新計分。A 的 nDCG@10 由 75.92% 降至 75.81%，B1、B2 同樣各降約 0.11 個百分點。

| 組別 | Anchor@10（%） | nDCG@10（%） | Recall@20（%） | Recall@50（%） |
| --- | ---: | ---: | ---: | ---: |
| A | 90.11 | 75.81 | 88.51 | 93.11 |
| B1 | 90.11 | 76.83 | 88.26 | 93.54 |
| B2 | 90.11 | 76.79 | 89.72 | 93.49 |
| C1 | 93.41 | 81.45 | 92.25 | 94.71 |
| C2 | 92.31 | 81.09 | 91.87 | 96.19 |

下表為百分點差值及 95% 配對 bootstrap 區間。沿用 Phase 2 的種子 499，以查詢輪次為單位配對重抽 10,000 次。Anchor@10 有 91 個有效輪次，其餘三項各有 103 個。

| 比較 | Anchor@10 | nDCG@10 | Recall@20 | Recall@50 |
| --- | ---: | ---: | ---: | ---: |
| B1 − A | 0.00 [−3.30, +3.30] | +1.02 [−1.22, +3.12] | −0.25 [−2.29, +1.78] | +0.43 [−1.61, +3.03] |
| B2 − A | 0.00 [−3.30, +3.30] | +0.98 [−1.26, +3.21] | +1.21 [−1.24, +4.10] | +0.38 [−1.61, +2.87] |
| C1 − A | +3.30 [0.00, +7.69] | +5.65 [+1.33, +10.28] | +3.74 [+1.10, +6.90] | +1.61 [−1.85, +5.22] |
| C2 − A | +2.20 [−2.20, +6.59] | +5.29 [+1.03, +9.80] | +3.37 [+0.80, +6.52] | +3.09 [+0.51, +6.39] |
| C1 − B1 | +3.30 [0.00, +7.69] | +4.62 [+0.58, +8.91] | +3.99 [+1.53, +6.94] | +1.17 [−3.09, +5.34] |
| C2 − B2 | +2.20 [−2.20, +6.59] | +4.30 [+0.25, +8.53] | +2.16 [−1.23, +5.46] | +2.71 [+0.44, +5.59] |
| C2 − C1 | −1.10 [−3.30, 0.00] | −0.36 [−2.05, +1.32] | −0.38 [−1.02, +0.16] | +1.48 [−0.06, +3.88] |

### 訓練擬合與開發集表現

有效輪數與各欄百分比依序為 anchor@10／nDCG@10／recall@20／recall@50。最新 100 筆子集依全目錄原順位計分。Phase 2 已檢查這 100 筆的資料集 ID 與本輪沿用的 B-v4 正負例無交集。

| 子集 | 有效輪數 | A | B1 | B2 | C1 | C2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 簡單 | 23/24/24/24 | 100.00/89.33/93.67/98.08 | 100.00/89.10/94.22/99.02 | 100.00/88.99/94.46/99.02 | 100.00/91.19/96.75/98.53 | 100.00/91.02/96.06/98.28 |
| 中等 | 33/39/39/39 | 93.94/76.13/94.05/98.58 | 96.97/79.53/92.20/96.15 | 96.97/79.11/93.34/96.44 | 96.97/86.30/96.70/98.70 | 93.94/85.05/96.99/98.70 |
| 困難 | 35/40/40/40 | 80.00/67.37/80.00/84.79 | 77.14/66.83/80.83/87.71 | 77.14/67.21/83.33/87.29 | 85.71/70.88/85.21/88.54 | 85.71/71.28/84.38/92.50 |
| 跨語合計 | 2/2/2/2 | 100.00/66.31/100.00/100.00 | 100.00/66.31/75.00/75.00 | 100.00/66.31/75.00/75.00 | 100.00/91.31/100.00/100.00 | 100.00/72.86/100.00/100.00 |
| 最新 100 筆 | 5/7/7/7 | 80.00/49.49/85.71/85.71 | 80.00/52.45/71.43/100.00 | 80.00/46.85/71.43/85.71 | 80.00/51.87/85.71/85.71 | 80.00/51.87/85.71/85.71 |

從 C1 到 C2，固定訓練 probe loss 由 0.01004 降至 0.00185，整體 dev nDCG@10 卻下降 0.36 點，跨語 nDCG@10 也由 91.31% 降至 72.86%。最新 100 筆子集四項分數持平，困難子集的 nDCG@10 和 recall@50 仍上升。這是第二輪可能開始過度擬合的跡象。整體 nDCG@10 的配對區間跨零，跨語只有 2 輪，最新子集也僅 7 輪可計 nDCG@10，現有證據無法確認普遍的泛化退化。

## 決策

延續 Phase 2 的停止規則。候選相對 A 的 nDCG@10 或 anchor@10 必須增加至少 3 個百分點，且 recall@50 持平或上升。以未四捨五入的點估計判門檻，配對區間呈現量測不確定性。

**C1 與 C2 均通過開發集門檻，進入協調者的獨立保留集驗證。** C1 的 nDCG@10、anchor@10 分別提升 5.65、3.30 點，recall@50 提升 1.61 點。C2 的 nDCG@10 提升 5.29 點，recall@50 提升 3.09 點。保留集驗證仍待執行，產品採用取決於後續驗收。

若保留集未能確認成效而停止微調，重啟須有新的評測證據，可來自下列任一項。

- 更難或更大的開發集，足以分辨小於 3 個百分點的差異。
- 真實的 catalog 查詢，並由人工判定相關性。

## 重現

探測使用 OpenCC 1.4.2。以 `embedding.split_probe` 的 `fetch` 取得公開切分，再以 `prepare` 讀取 Arm R 的公開輸入與標註，最後以 `baseline` 和 `granite` 在 CPU 計分。來源、權重、設定及候選輸入雜湊保存在私有執行紀錄。

以 Phase 2 的訓練入口指定 Phase 2b 設定，產生 C1、C2 的 FP32 與 Q8_0 權重。延用原本的轉檔、向量收據和 `embedding.evaluate rank`。以 Phase 2 最終判定為起點，保留 A、B1、B2 的原始排序，合併 C1、C2 的盲評與協調者裁定，再以同一份池計分。[訓練入口](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/scripts/run-embedding-arm.sh)

```sh
python -m embedding.pool "$WORK" compare --arms A B1 B2 C1 C2 \
  --paired B1 C1 --paired B2 C2 --paired C1 C2
```

### 協調者保留集驗證

在產品 CPU 的研究時段執行。以 `RESEARCH_PYTHON` 指定開發集使用的 Python
環境，`PHASE2_WORK` 指向存有 A 目錄向量的 Phase 2 工作目錄，
`PHASE2B_WORK` 指向 Phase 2b 工作目錄，`BAKEOFF` 指向原始比較資料目錄。
`QUESTIONS` 為協調者的題組，`PRIVATE_OUTPUT` 須位於 repository 外且
父目錄已存在。工具可建立 0700 目錄，也可使用現有的自有 0700 目錄。

```sh
nice -n 19 taskset -c 0-7 unshare -Urn sh -c \
  'ip link set lo up || exit 2; exec "$@"' sh \
  "$RESEARCH_PYTHON" -B -m embedding.holdout \
  --questions "$QUESTIONS" --arms A C1 C2 \
  --work "$PHASE2B_WORK" --baseline-work "$PHASE2_WORK" \
  --bakeoff "$BAKEOFF" --private-output "$PRIVATE_OUTPUT"
```

標準輸出為整體及各難度的彙總 JSON。指標以 0 到 1 的比例表示，
配對差值與 95% 區間使用同一尺度。三項指標均以有 anchor 的查詢輪次
計分。保留集使用題組內的全部 anchor，開發集重現則依 Phase 2
原先裁定過的 anchor 計分。逐輪 key 與排名存於 0600 的
`rankings.jsonl`。這個模式執行失敗時以狀態 2 結束，標準錯誤輸出固定錯誤碼。

#### 加入逐筆評分

使用 `--qrels` 指定 0600 的 TREC 評分檔。每列依序是 turn key、`Q0` 或
`0`、dataset ID，以及 0／1／2 的評分。使用 `--arms A C1` 或
`--arms A C2` 比較原版與一個候選。採用評估須使用 `--end-to-end-rankings`
提供同一組回合與 arm 的產品最終排名。向量排名可當場產生，也可用
`--vector-rankings` 指定已凍結的排名，此時保留集不需要
`--work`、`--baseline-work` 或 `--bakeoff`。
兩個排名輸入都是 0600 的逐回合 JSONL，欄位為 `key` 和 `ranks`。
`ranks` 以 arm 為索引，每個值是依名次排列的 dataset ID 清單，無結果時用空清單。

兩個階段各輸出 nDCG@10、正分資料集的 recall@10、已知目標的
success@10，以及候選減原版的配對差值。nDCG@10 的區間以題為單位重抽樣，
每次保留該題全部有分數的回合，success@10 差值以回合數表示。
前十名若有未評分配對，程式以狀態 2 結束，標準輸出為空，標準錯誤只列各 arm
的未評分配對數。同一 arm 的同一配對即使出現在兩階段也只計一次。
`--allow-unjudged-as-zero` 會將未評分結果視為零分，並標記
`not for adoption decisions`。只跑向量階段或同時評多個候選也會標記。

## References

- Contrastive loss (InfoNCE): van den Oord et al., [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748)
- GradCache: Gao et al., [Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup](https://arxiv.org/abs/2101.06983)
- AdamW: Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
- BM25: Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019)
- NQ: Kwiatkowski et al., [Natural Questions: A Benchmark for Question Answering Research](https://aclanthology.org/Q19-1026/)
- BEIR: Thakur et al., [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663)
- MIRACL topics and judgments: Zhang et al., [MIRACL: A Multilingual Retrieval Dataset Covering 18 Diverse Languages](https://aclanthology.org/2023.tacl-1.63/)
- NoMIRACL, only for the passage texts of the MIRACL dev positives: Thakur et al., [“Knowing When You Don’t Know”: A Multilingual Relevance Assessment Dataset for Robust Retrieval-Augmented Generation](https://aclanthology.org/2024.findings-emnlp.730/)
- Granite Embedding Multilingual R2 97M, the control model of the overlap test: Awasthy et al., [Granite Embedding Multilingual R2 Models](https://arxiv.org/abs/2605.13521)
- nDCG with exponential gain: Järvelin and Kekäläinen, [Cumulated gain-based evaluation of IR techniques](https://doi.org/10.1145/582415.582418); Burges et al., [Learning to rank using gradient descent](https://doi.org/10.1145/1102351.1102363)
- Bootstrap interval: Efron and Tibshirani, [Bootstrap Methods for Standard Errors, Confidence Intervals, and Other Measures of Statistical Accuracy](https://doi.org/10.1214/ss/1177013815)
