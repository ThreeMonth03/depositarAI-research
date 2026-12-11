# Arm B 第一階段公開資料抽查

2026-12-11，研究 Issue #1。**已停損。** 私有候選池共 13,660 對。
臺灣、Data.gov、CLIRMatrix 分別占 41.00%、11.27%、10.76%，
各抽 10 對的壞對率為 30%、20%、30%，均超過停損門檻。
臺灣與美國問題集中在描述缺少查詢要求的細節或僅重複標題。
CLIRMatrix 有錯誤實體配對，也有以較大的地理範圍取代特定地點的配對。

## 來源、授權與抽查

依各來源對查詢做固定雜湊排序後抽查 66 對正例，共 18 對不合格。
抽查以實體、必要條件、文字語別及配對類型判斷。表內對數均為
去污染前的候選數。版本與署名全文見 [來源設定](../embedding/arm_b.toml)。
SHA-256 使用依檔名排序的 `[檔名, SHA-256]` 序列，以緊密 JSON 編碼
後計算。原始快照與逐檔清冊留在私有工作目錄。

| 來源 | 候選對數及查詢語言 | 標註／文字授權 | 壞對／抽查（率） | 來源快照 SHA-256 |
|---|---|---|---:|---|
| [臺灣](https://data.gov.tw/license) | 5,600 zh-Hant | 欄位配對／政府資料開放授權第 1 版 | 3/10（30%） | `9a1c378bdc26782652ed04495b8474895c843a82c267557473305353dba3a0ea` |
| [Data.gov](https://resources.data.gov/catalog-api/) | 1,540 en | 欄位配對／明示 CC0 或聯邦公有領域 | 2/10（20%） | `6cedbc2ccef1c7ad8406d4a8072ed8a4f8af20b005e76d448486e17442b881d8` |
| [e-Gov](https://data.e-gov.go.jp/info/ja/terms) | 881 ja | 欄位配對／中央機關目錄 PDL 1.0 | 2/3（67%） | `8bba3c7ecbd136e0c6ff51d8a0f3a2c501afc3f20c8045913bde9c820040ccef` |
| [歐盟](https://data.europa.eu/en/copyright-notice) | 各 70 nl、de、es、fr | 欄位配對／入口可放棄的目錄權利 CC0 | 1/3（33%） | `aad15854d36666771c33b78ede16f5661e6623d3f9146443a617d235a1cf8bf1` |
| [馬來西亞](https://data.gov.my/data-catalogue/datasets) | 140 ms→en | 欄位配對／CC BY 4.0 | 0/3（0%） | `9d07c1c975aa2429d4dfd5619cbef3c6b82c76889ba7cc4fea6922c997cc5378` |
| [NTCIR-15](https://huggingface.co/datasets/mpkato/ntcir_data_search) | 47 en、44 ja | CC BY 4.0／依個別來源，採 e-Stat、明示 CC0 或美國政府作品 | 2/3（67%） | `fffb93d04142c8843081d7608afd356932d4898b88e60bbb139e46a6b98c84c8` |
| [DRCD](https://github.com/DRCKnowledgeTeam/DRCD) | 909 zh-Hant | CC BY-SA 3.0／中文維基 CC BY-SA 3.0 | 0/3（0%） | `41c42bc5c6875d31ea9dcffd82ac07cfc2957b09d7868895c13e169b17610342` |
| [Mr. TyDi](https://huggingface.co/datasets/castorini/mr-tydi) | 630 en、210 ja、210 id、各 140 ko、th、ru | Apache-2.0／維基快照 CC BY-SA 3.0 | 0/3（0%） | `17b3cdb0a6c97364fa2eaa40c867821b2ab3fa8cd15eda63e8175e3e28a1bb2a` |
| [JQaRA](https://github.com/hotchpotch/JQaRA) | 210 ja | JAQKET CC BY-SA 4.0／日文維基 CC BY-SA 4.0 | 0/3（0%） | `7951e6ac984dbf36b3f24fe84305cd6e244d35b42f496a93a100c43f195eb918` |
| [CLIRMatrix](https://www.cs.jhu.edu/~shuosun/clirmatrix/) | 350 tl、280 nl、210 vi、各 140 ms、de、es、zh-Hans、70 fr | CC BY 4.0／簡明英文維基 CC BY-SA 3.0 | 3/10（30%） | `a6331faea245299dda3311cf5bba404d991486b516880cd31a6eca8132b7f94f` |
| [XOR-TyDi](https://nlp.cs.washington.edu/xorqa/) | 105 ja→en | CC BY-SA 4.0／發布版 CC BY-SA 4.0 及英文維基快照 CC BY-SA 3.0 | 2/3（67%） | `6b6def2fedeabf5bd44ba82dcb0b14f22da2676ded81b2516949542d7d886e72` |
| [Wikidata](https://www.wikidata.org/wiki/Wikidata:Licensing) | 280 zh-Hant、210 en、70 ja | CC0／CC0 | 0/3（0%） | `215a8cf342aae726060025e44f5236de9d978d021503334636b799f476140b3e` |
| [iTaigi](https://github.com/ChhoeTaigi/ChhoeTaigiDatabase) | 210 nan-TW→zh-Hant | CC0／CC0 | 0/3（0%） | `077fbc029687cec2f280b95d8efc8fa294f4a7089ac51eaf0337a303487af718` |
| [客委會開放文本](https://data.gov.tw/dataset/176307) | 26 hak-TW | 欄位配對／目錄標政府資料開放授權第 1 版，個別作品權利待核 | 3/3（100%） | `075594237c25eb24313e059c3b4e15af120ca08fb45ce857e70bc8c664438629` |
| [原民會核定部落](https://data.gov.tw/dataset/7093) | 48 ami、46 tay、25 pwn、17 bnn、9 trv、8 xsy、4 pyu、3 sdq、各 2 dru、sxr、szy、各 1 ckv、tao | 欄位配對／政府資料開放授權第 1 版 | 0/3（0%） | `6eecf3977a5d22a6f0524ff84018dc2b364bf6cf94a19971f72be17303f64d0c` |

歐盟樣本顯示入口語言欄位可能誤標。客語樣本為標題配開放文本，
三對都欠缺可驗證的別名關係。來源選取排除了參與發布的中國組織、
限非商業及限研究的來源。候選配對來自公開欄位或既有標註。

## 去重、訓練與交接

產品主機以低優先序、最多 8 個 CPU 執行緒開始比對 #499 開發題，
停損時中止。開發集與最新 100 筆公開目錄的鏡像剔除均未產出計數。
BM25 與基底向量負例挖掘未執行。沒有可交付的訓練集。

研究機唯讀查得 GTX 1080 Ti、11,264 MiB、CUDA compute capability 6.1。
FP32 的 500 對、10 分鐘試跑未執行，速度與顯存峰值皆無量測。

協調者可在產品主機執行以下僅輸出計數的 CLI，傳入自己管理的題目檔。
封存內容未開啟。零重疊回傳 0，有重疊回傳 1，執行失敗回傳 2。

```sh
python -m embedding.dedup --pairs "$TRAINING_PAIRS" \
  --questions "$COORDINATOR_QUESTIONS" --cpu-model "$DEDUP_CPU_MODEL"
```

後續若完成合格資料，Phase 2 需對基底與微調版各自的前 10 名補判，
對未判樣本採兩名盲判與協調者仲裁。先補判再比較，記錄各模型新增判定
數與補判前後分數，依配對信賴區間決策。 [Issue #1](https://github.com/ThreeMonth03/depositarAI-research/issues/1#issuecomment-7618479175)
