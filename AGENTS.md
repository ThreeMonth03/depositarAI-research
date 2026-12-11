# Agent workflow

這個 repository 是公開的。每一次 push、Issue、PR 與留言都等於發布。

## 發布前必查

- 不提交評測題目、qrels、保留集內容、逐題輸出或從它們推導出的文字。報告只放彙總數字與 turn key。
- 不提交訓練資料、向量、模型權重、MLflow runs、壓縮檔或大型資料檔。`.gitignore` 不是唯一防線：提交前看 `git status` 與 diff。
- 不寫主機名稱、內部 IP、帳號、絕對路徑、憑證、token 或 SSH 設定。路徑用環境變數（例如 `RESEARCH_DATA_DIR`）或未提交的本機設定。
- 不寫個人動機或與研究無關的個人資訊。

## 資料與機器

- 研究 GPU 機器只放公開 catalog 文字、公開授權資料與模型權重；不放任何評測題或 qrels。
- 產品主機的 GPU 只給線上服務使用。產品主機上的研究以 CPU 執行，限 8 threads 並使用 `nice`，每日 20:05–20:45 UTC 暫停。
- 保留集只由協調者執行，只輸出彙總。其他 agent 不讀取、不列出它的檔案。
- 需要書面許可的語料（例如 FormosanBank、族語辭典批次使用）在取得許可前不使用。

## 實驗流程

- 一個 Issue 對應一個可驗證的研究成果：假設、資料、指標、停止規則與驗收條件先寫清楚。
- 每次實驗記錄程式版本、設定、資料與權重的 SHA-256，以及結果。MLflow 使用本機檔案後端。
- 報告寫在 `reports/`，說明實際跑了哪些驗證、哪些仍未知。
- 研究結論要改變產品時，在產品 repository 開 Issue，連回報告與可重現的 commit。
- Commit 保持小而有邏輯；PR 使用 squash merge。
