# Arm R 第一階段公開檢索配對

## Correction, 2026-12-22

This set was built as a control, but it never became one ([#26](https://github.com/ThreeMonth03/depositarAI-research/issues/26)). It was
trained only with the first recipe (SGD, batch 4), which didn't help Arm B
either. The recipe that later helped Arm B was never tried on it. The two sets
also differ in more than their source: every pair here has a hard negative, but
only 430 of the 9,030 pairs in B-v4 do.

The code of this study is at the tag [`archive/first-round`](https://github.com/ThreeMonth03/depositarAI-research/tree/archive/first-round).

## Original report

Arm R 供研究 Issue #1 的 Phase 2 在相同訓練設定下比較 A、B 與 R。
R 採用人工標註的公開訓練集，目標為 9,000 對，接近 Arm B v3 的
9,032 對；後續盲檢修正的 v4 有 9,030 對。NQ、SQuAD、HotpotQA、FEVER 與 MIRACL 的選擇參考
[Granite Embedding 論文第 3 節](https://arxiv.org/html/2502.20204v1#S3)。

## 來源與重建

使用 [設定](https://github.com/ThreeMonth03/depositarAI-research/blob/archive/first-round/embedding/arm_r.toml) 所列的版本、配額、署名及授權。
DRCD 使用指定 commit 的 `DRCD_training.json`，以 `drcd.json` 存放。
SQuAD 使用 1.1 訓練檔。NQ、HotpotQA、FEVER 使用 BEIR 壓縮檔中的
`qrels/train.tsv`，從各自完整語料庫以 SQLite FTS5 BM25 挖掘一筆負例。
BM25 使用最多六個查詢詞，每詞命中的文件最多 50,000 筆，排除所有已標相關段落及同名文章。
BEIR 索引採本機磁碟上的 SQLite 匿名暫存資料庫。
DRCD 與 SQuAD 以字元 trigram BM25 在各自訓練檔內選負例，排除同文章及含有已知答案的段落。

MIRACL 九語使用官方版次的 `topics` 與 `qrels` 訓練 TSV，檔名沿用上游。
每語的 Wikipedia 段落可由 [MIRACL 段落快取](https://huggingface.co/datasets/crystina-z/miracl_bm25_negative)
取得，按設定的 revision 下載 `miracl_train_bm25_neg_top100_random30.<lang>.jsonl.gz`，
存為 `miracl-<lang>.jsonl.gz`。依官方 ID 聯結，正例限 qrel 1，負例限 qrel 0。
優先每題取一筆，正例不足時可用同題其餘 qrel 1 補至配額。
中文查詢與正負段落皆用 OpenCC 1.4.2 的 `s2twp` 轉為繁體，清冊記錄轉換。
段落 ID 加上來源與語言前綴，供 Phase 2 正確辨識跨語料的同號段落。

把資料放入 `ARM_R_DIR/inputs`。工作目錄用 0700，輸入用 0600。Python
需支援 SQLite FTS5 與指定版 OpenCC。去重在產品主機以 Arm B 的 CPU 模型、
開發題與公開快照執行。建置最多用三個低優先序處理程序，去重限制為八個 CPU 執行緒。
清冊、輸入與產物保留在私有工作目錄。

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
nice -n 19 "$CPU_PYTHON" -B -m embedding.arm_r "$ARM_R_DIR"
nice -n 19 "$CPU_PYTHON" -B -m embedding.dedup --dev \
  --pairs "$ARM_R_DIR/candidates.jsonl" --questions "$DEV_QUESTIONS" \
  --cpu-model "$DEDUP_CPU_MODEL" --snapshot "$PUBLIC_CATALOG_SNAPSHOT" \
  --output "$ARM_R_DIR/training-dev-filtered.jsonl"
"$CPU_PYTHON" -B -m embedding.arm_r_audit "$ARM_R_DIR" sample
```

`licences.json` 沿用 Arm B 的來源清冊格式，每筆列標註與段落授權、版次、
語別筆數、各檔 SHA-256。另有私有執行清冊記錄程式、設定、模型、去重輸入與產物雜湊。

## 執行結果

共建置 9,000 對，每對一筆負例。對照 140 個開發集回合，命中 0 對。
最新 100 筆鏡像過濾命中 4 對，兩項同時命中 0 對，合計保留 8,996 對。

| 來源 | 過濾前 | 保留 | 正例 bad（評審 1／2） | 負例 false_negative（評審 1／2） | 分歧 |
|---|---:|---:|---:|---:|---:|
| MIRACL | 4,500 | 4,498 | 4／6 | 1／1 | 2 |
| DRCD | 1,000 | 1,000 | 0／0 | 0／0 | 0 |
| NQ | 1,000 | 999 | 1／1 | 1／1 | 0 |
| HotpotQA | 900 | 900 | 2／6 | 1／0 | 5 |
| FEVER | 800 | 799 | 0／0 | 1／1 | 0 |
| SQuAD | 800 | 800 | 0／0 | 0／0 | 0 |

兩位評審各判 80 筆正例、40 筆負例，合計 7 筆分歧。
兩位都判為 bad 的正例有 7 筆，都判為 false_negative 的負例有 3 筆。
正負例皆無 unsure。HotpotQA 占了 5 筆分歧，其中 4 筆為正例。

雙盲抽查跨六個來源，涵蓋 MIRACL 的九種語言。兩個獨立的 `codex exec`
只看盲碼、查詢和段落。負例另附參考正例。逐筆判定分別存成 0600 的
`judge1.jsonl` 和 `judge2.jsonl`，再用同一盲檢 CLI 的 `compare` 指令匯出分歧。
分歧留在私有檔，由協調者覆核。
完成兩項過濾後，訓練配對以 0600 交接，由協調者執行保留集過濾。

## References

- BM25: Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019)
- BEIR: Thakur et al., [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663)
- MIRACL: Zhang et al., [MIRACL: A Multilingual Retrieval Dataset Covering 18 Diverse Languages](https://aclanthology.org/2023.tacl-1.63/)
- DRCD: Shao et al., [DRCD: a Chinese Machine Reading Comprehension Dataset](https://arxiv.org/abs/1806.00920)
- NQ: Kwiatkowski et al., [Natural Questions: A Benchmark for Question Answering Research](https://aclanthology.org/Q19-1026/)
- HotpotQA: Yang et al., [HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering](https://aclanthology.org/D18-1259/)
- FEVER: Thorne et al., [FEVER: a Large-scale Dataset for Fact Extraction and VERification](https://aclanthology.org/N18-1074/)
- SQuAD: Rajpurkar et al., [SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://aclanthology.org/D16-1264/)
