# Arm B 第一階段公開資料配對

## Correction, 2026-12-22

Four reviews for [#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26) checked this data set again. The numbers further
down are unchanged. These points were wrong or missing.

- **The first spot check wasn't human.** The rebuild steps call it 人工 (human).
  The agent that built the data did it.
  [Statement in #1](https://github.com/ThreeMonth03/depositarAI-research/issues/1#issuecomment-7624604994)
  The later blind check of v3 had two independent reviewers. The records don't
  say who or what they were.
- **Nobody verified that the 105 "mirrors" (鏡像) are mirrors.** An embedding
  screen removed them because their cosine with one of the newest 100 catalog
  records was at least 0.88. That shows that the texts are close, not that they
  are copies. No removed pair shares an ID with these records. Among all 108
  removed pairs, the highest trigram overlap is 0.42 for a title and 0.12 for a
  text. A translated copy could look like this too.
- **The Taiwan "tags" are mostly column names.** The portal's export has no tag
  field, so the builder used the field that describes the columns of a table.
  1,914 of the 3,871 Taiwan queries are made this way.
- **Title and tag queries are copied from their own document.** This holds for
  all 5,906 of them, 65% of the training set. Each part of such a query appears
  word for word in the positive document.
- **The portal records aren't a random sample.** The US records are the first
  6,000 in the portal's "relevance" order. The Japanese ones are 2,900 of
  18,830, mostly the newest.
- **The code that was merged can't rebuild this set.** It changed after the set
  was built. With the same input files it gives 9,296 candidates instead of 9,426,
  and 99 of the 9,030 final pairs are missing. The code that built the pool is
  tagged [`data-b-v4`](https://github.com/ThreeMonth03/depositarAI-research/tree/data-b-v4). The last step is
  `filter_mined.py` at commit [`4709337`](https://github.com/ThreeMonth03/depositarAI-research/blob/4709337ce17a2e36488b75f44baa83106f687ff3/embedding/filter_mined.py). On 2026-12-22, this version
  turned the stored v3 file into v4 again, with the same SHA-256. The screens
  between the pool and v3 weren't repeated. The receipt of the dev screen names
  commit `b085764`, which isn't in this repository. The input files aren't
  published, and no script fetches them.

The final counts for each source and language are in the
[data card](../embedding/DATA_CARD.md#composition).

The code of this study is at the tag [`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round).

## Original report

研究 Issue #1，第二輪。首輪因臺灣、Data.gov、CLIRMatrix 壞對率超標停損。
本輪保留完整檢索欄位，以標題及同筆標籤或欄位詞組查詢。歐盟用宣告語別及固定種子的
langdetect 核對原文，版本見 [依賴](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/requirements-arm-b.txt)。NTCIR-15 的抽查使用 L2 與完整紀錄，少數語言採同項 Wikidata CC0 標籤。各版次及授權見 [來源設定](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/arm_b.toml)。

對 9,426 對候選按來源做固定雜湊抽樣，判斷文件能否支持查詢的關鍵實體與條件。
占比超過 10% 的來源各抽 20 對，其餘各 5 對。共判 120 對，排除已判的 10 個壞對。

| 來源 | 候選對數 | 壞對／抽查 | 壞對率（Wilson 95% 區間） |
|---|---:|---:|---:|
| 臺灣 | 4,000 | 0/20 | 0%（0–16.1%） |
| Data.gov | 1,100 | 0/20 | 0%（0–16.1%） |
| e-Gov | 750 | 0/5 | 0%（0–43.4%） |
| 歐盟 | 200 | 1/5 | 20%（3.6–62.4%） |
| 馬來西亞 | 100 | 0/5 | 0%（0–43.4%） |
| NTCIR-15 | 91 | 5/5 | 100%（56.6–100%） |
| DRCD | 650 | 0/5 | 0%（0–43.4%） |
| Mr. TyDi | 1,050 | 2/20 | 10%（2.8–30.1%） |
| JQaRA | 150 | 2/5 | 40%（11.8–76.9%） |
| Wikidata | 1,065 | 0/20 | 0%（0–16.1%） |
| iTaigi | 150 | 0/5 | 0%（0–43.4%） |
| 原住民族官方名稱 | 120 | 0/5 | 0%（0–43.4%） |

四個主要來源均未超過 10% 壞對率。NTCIR 的 L2 仍有錯配，JQaRA 有條件欠缺，歐盟有混語標籤。

歷史 v1 製程在產品主機以低優先序、最多 8 個 CPU 執行緒比對 #499 開發集 140 個回合，移除 3 對。以公開快照的最新 100 筆比對且移除 105 個鏡像配對，兩項合計保留 9,308 對。
BM25 與 EmbeddingGemma 2 向量從同入口挑選標題相近、地點、年份或機關有差異的負例。
四個入口的 5,943 對中，300 對有一個負例，295 對各有 BM25 與向量負例，其餘保留正例。
GTX 1080 Ti 以 FP32 試跑 500 對、共 742 個負例。600.0 秒完成 2,465 次配對更新，每秒 4.11 對。PyTorch CUDA 峰值配置 2,629 MiB、峰值保留 4,446 MiB。
私有清冊記錄程式、設定、來源與產物 SHA-256，清冊雜湊為 `c6a4f0b5b0b895e7ddb18f0540c4a8ac43b364ac09541b032c4db586d43af71e`。

## 重建訓練集

以下路徑皆由操作者填入。使用專用的 0700 工作目錄，輸入及產物為 0600。
保留歷史的人工抽查結果、公開快照、CPU 模型和挖掘產物，並以私有清冊核對 SHA-256。
在產品主機的 v1 checkout（`8d8bc12e`）執行開發集與最新 100 筆鏡像過濾，
再以原本的挖掘產物補入負例。

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
cd "$V1_CODE"
nice -n 19 "$CPU_PYTHON" -B -m embedding.dedup \
  --pairs "$REVIEWED_PAIRS" --questions "$DEV_QUESTIONS" \
  --cpu-model "$DEDUP_CPU_MODEL" --snapshot "$PUBLIC_CATALOG_SNAPSHOT" \
  --output "$REBUILD_DIR/filtered.jsonl"
nice -n 19 "$CPU_PYTHON" -B - "$REBUILD_DIR" "$MINED_PAIRS" <<'PY'
import sys
from pathlib import Path
from embedding.artifacts import jsonl, private_directory, private_file, write_jsonl

work = private_directory(Path(sys.argv[1]))
def key(row):
    return row["source"], row["language"], row["query"], row["document"]["id"]

mined = {key(row): row["negatives"] for row in jsonl(private_file(Path(sys.argv[2])))}
rows = jsonl(private_file(work / "filtered.jsonl"))
write_jsonl(work / "training.jsonl",
            (dict(row, negatives=mined.get(key(row), [])) for row in rows))
PY
```

協調者獨自在產品主機執行保留集過濾，終端只輸出計數。歷史上協調者從
9,308 對移除 7 對，重查為 0。接著排除 NTCIR-15 與 JQaRA 共 234 對，
得到 v1 的 9,067 對。重建相同 v1 時，`V1_AFTER_HELDOUT` 指向當時保留的
私有配對。修正後重跑保留集的結果另存於 `REPLAY_AFTER_HELDOUT`，配對數可能改變。
[協調者的資料決策](https://github.com/ThreeMonth03/depositarAI-research/issues/1#issuecomment-7620972192)

```bash
cd "$FIXED_CODE"
# 以下過濾及重查只由協調者執行。
nice -n 19 "$CPU_PYTHON" -B -m embedding.dedup \
  --pairs "$REBUILD_DIR/training.jsonl" --questions "$COORDINATOR_QUESTIONS" \
  --cpu-model "$DEDUP_CPU_MODEL" --output "$REPLAY_AFTER_HELDOUT"
nice -n 19 "$CPU_PYTHON" -B -m embedding.dedup \
  --pairs "$REPLAY_AFTER_HELDOUT" --questions "$COORDINATOR_QUESTIONS" \
  --cpu-model "$DEDUP_CPU_MODEL"

nice -n 19 "$CPU_PYTHON" -B - "$V1_AFTER_HELDOUT" "$REBUILD_DIR" <<'PY'
import sys
from pathlib import Path
from embedding.artifacts import jsonl, private_directory, private_file, write_jsonl

work = private_directory(Path(sys.argv[2]))
rows = list(jsonl(private_file(Path(sys.argv[1]))))
kept = [row for row in rows if row["source"] not in {"ntcir", "jqara"}]
write_jsonl(work / "training-v1.jsonl", kept)
print(len(rows), len(rows) - len(kept), len(kept))
PY
```

v2 以正式 v1 的私有檔案為輸入，在產品主機以修正後的去重覆核開發集。
重查涵蓋每對的查詢、正負例完整文字、標題、描述及個別標籤。鏡像與來源的
排除沿用 v1，新版負例規則適用於後續挖掘。140 個開發集回合與 v1 的
9,067 對比對後，移除 35 對，v2 保留 9,032 對。輸入、產物、程式、設定與
CPU 模型的 SHA-256 另記於私有清冊。協調者可依上方重查指令覆核 v2。

```bash
nice -n 19 "$CPU_PYTHON" -B -m embedding.dedup \
  --dev --pairs "$REBUILD_DIR/training-v1.jsonl" --questions "$DEV_QUESTIONS" \
  --cpu-model "$DEDUP_CPU_MODEL" --output "$REBUILD_DIR/training-v2.jsonl"
```

### 盲檢與 v4

協調者以修正後的規則覆核 v2 的保留集重疊，移除 0 對，得到 v3。
兩位獨立評審各自盲判 v3 的 220 個樣本，其中 218 個判定一致，其餘 2 個由協調者仲裁。
160 個正例中 158 個合格，2 個不合格皆來自 Mr. TyDi。標籤查詢的 20 個負例中有 8 個是假負例，
因為查詢未指定地點或年份。標題查詢的 40 個負例中有 3 個是假負例，其中 2 個是泛稱標題的具體版本。

v4 從 v3 移除兩筆已判定不合格的正例。標籤查詢保留正例並移除所有挖掘負例。
標題查詢與負例標題經 NFKC 正規化及大小寫折疊後，以中日韓字元或其他文字的詞為單位比較。
只要負例標題涵蓋查詢的所有詞元，就移除該負例。負例全數移除時仍保留正例。
v4 只做刪減，沿用 v3 的去重結果。

| 訓練集 | 配對 | 有負例的配對 | 負例 |
|---|---:|---:|---:|
| v3 | 9,032 | 593 | 888 |
| v4 | 9,030 | 430 | 662 |

v4 的 SHA-256 為 `880d2c2f20759331302eac5d980ebc85095b083856a436496325d6f54e1ee3fe`。
重建時用正式 v3、私有盲檢索引 `BLIND_KEY` 與仲裁結果 `ARBITRATION`。
索引使用 v3 的列位置，過濾程式會先核對輸入的 SHA-256。

```bash
cd "$V4_CODE"
nice -n 19 "$CPU_PYTHON" -B -m embedding.filter_mined \
  "$REBUILD_DIR/training-v3.jsonl" "$REBUILD_DIR/training-v4.jsonl" \
  --input-sha256 218084d5e2bfe2a4b4c4a729bfef2541fd9769843575c932fdd5abab38fac181 \
  --blind-key "$BLIND_KEY" --arbitration "$ARBITRATION"
(
  cd "$REBUILD_DIR"
  umask 077
  sha256sum training-v4.jsonl > training-v4.sha256
)
```

Phase 2 先用雙盲及仲裁補判兩個模型各自前 10 名的未判結果，再依配對信賴區間比較。 [評測要求](https://github.com/ThreeMonth03/depositarAI-research/issues/1#issuecomment-7618479175)

## 已知限制

- 被排除的原始紀錄若未出現在候選資料中，其別名仍可能被選為困難負例。
- 歐盟資料的短英文標題搭配德文描述時，仍可能通過語別檢查。

## References

- BM25: Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019)
- Wilson interval: Wilson, [Probable Inference, the Law of Succession, and Statistical Inference](https://doi.org/10.1080/01621459.1927.10502953)
- EmbeddingGemma 2: Schechter Vera et al., [EmbeddingGemma 2: Unified and Efficient Multimodal Representations](https://arxiv.org/abs/2610.37364)
- DRCD: Shao et al., [DRCD: a Chinese Machine Reading Comprehension Dataset](https://arxiv.org/abs/1806.00920)
- Mr. TyDi: Zhang et al., [Mr. TyDi: A Multi-lingual Benchmark for Dense Retrieval](https://arxiv.org/abs/2108.08787)
- NTCIR-15 Data Search: Kato et al., [Overview of the NTCIR-15 Data Search Task](https://research.nii.ac.jp/ntcir/workshop/OnlineProceedings15/pdf/ntcir/01-NTCIR15-OV-DATA-KatoM.pdf)
