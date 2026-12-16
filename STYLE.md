# 程式與文件維護規範

本規範以降低單人維護及交接成本為目的。機械式規則以根目錄 `ruff.toml`、
固定版本的工具及 CI 為準；責任邊界、命名與說明是否清楚，由 review 判斷。
修改時先讀附近程式，規範改善逐批進行，不順便重排無關檔案。

## 檔案與目錄命名

- 目錄負責 domain，檔名描述該目錄內的責任，不重複父目錄前綴。
  例如 `embedding/training.py` 與 `embedding/config.py`。
- 測試目錄對應來源 domain，保留 discovery 使用的 `test_` 前綴，例如
  `tests/test_training.py`；共用 fixtures 依用途命名。
- 保留工具規定的檔名，例如 `__init__.py` 與依賴 lock。不要為縮短名稱破壞工具的尋找規則。
- 平面的 `scripts/` CLI 保留可直接辨識用途的名稱，例如 `prepare_training_data.py`；
  從命令列呼叫時仍須能辨認操作對象。改名時同步處理 imports 與測試入口。

## Python

- 使用四個空白縮排、UTF-8 及 LF，字串使用雙引號。Ruff formatter 與 E501
  共同檢查79字元行寬；formatter 無法折行的註解與字串需人工整理。
  URL 等情況沿用 E501 內建例外，不新增整批忽略規則。
- 函式與變數使用 `snake_case`，類別使用 `CamelCase`，常數使用 `UPPER_CASE`。
  名稱應讓讀者辨識用途，不用註解彌補含糊命名。
- import 應能看出依賴來源，避免 wildcard import。跨責任邊界使用明確路徑；
  package initializer 保持輕量，不在 import 時讀秘密、啟動模型或執行訓練。
  搬移模組時同步更新呼叫端並刪除舊入口，不保留舊路徑轉接或測試專用 alias。
- 同一個步驟保持緊湊；較長函式以一個空行分隔不同步驟。
  當判斷、驗證、狀態轉換能獨立理解與測試時，將它們從 IO orchestration 抽出。
  不為每個 helper 新增 class、檔案或泛用 utils。
- 型別優先補在 資料契約、跨模組介面與重要狀態。舊型別寫法在相關修改時整理，
  不為形式一致而一次要求整個專案通過 strict type checking。

## Lint 與 CI

在 repository 外建立 Python 3.12 或 3.13 的 virtual environment。Linux x86-64
使用與 CI 相同的固定版本和雜湊。

```sh
python3 -m venv "$RESEARCH_LINT_ENV"
. "$RESEARCH_LINT_ENV/bin/activate"
python3 -m pip install --no-deps --require-hashes --only-binary=:all: -r requirements-test.lock
bash scripts/ci/install-static-tools.sh "$RESEARCH_LINT_ENV/bin"
make lint
BASE_SHA="$(git merge-base HEAD origin/main)" make lint-import-order
make audit-dependencies
```

- `make lint` 執行 Ruff formatter check、Vulture（100% 信心）、Import Linter、
  ShellCheck、actionlint 和 yamllint。YAML 檢查語法與重複鍵。
- Ruff 使用 `E4`、`E7`、`E9`、`F`、`E501`、`B`（沿用 `B023` 例外）、
  `PIE` 和 `C90`。McCabe 上限為 10，所有 Python 函式均適用。
  需要套用格式時執行 `python3 -m ruff format .`，再檢查 diff。
- Import Linter 維持 embedding、reranker 與 scope 程式的依賴方向。
- Ruff `I` 以 Git 的比較版本為基準，只對新增或修改的行阻擋未排序的 import。
  修改 import 時一併排序。PR 以目標分支版本為基準，push 以前一版為基準。
- OSV-Scanner 檢查兩個需求檔中固定的 Python 套件版本。
  Vulture 的低信心結果可供人工複查；刪除模組前仍須查入口與動態載入。

## 註解與 docstring

程式名稱與結構描述做了什麼；註解補上原因、不變量或無法由型別表達的限制。
不替明顯的呼叫寫步驟旁白，也不寫對話、任務或 review 歷程。

重要公開介面使用 docstring，摘要用一句完整的動作說明；多行說明在摘要後空一行。
明顯易懂的函式可以省略，避免只為滿足形式而重複函式名稱。
必要時交代參數、回傳值、錯誤、單位、所有權、資料形狀及副作用。
參數需要逐項說明時使用 Sphinx 的 `:param name:`、`:return:`、`:rtype:` 欄位，
不在同一介面混用不同 docstring 格式。實作內的 `#` 註解解釋選擇與限制。

安全檢查的理由應留在對應程式附近。抽出共用驗證前，先確認不同呼叫端具有相同
信任邊界；保留拒絕條件、錯誤分類與失敗恢復契約。

## 文件

- 先說明讀者要完成的事情，再提供必要的背景與步驟。README 只保留專案介紹、
  使用範圍與閱讀入口；操作指南說明前置條件、指令、預期結果與故障處理。
- 架構文件描述現行元件責任、資料流與採用原因；未採用的提案留在 issue／PR。
  一項操作或介面只有一個主要說明位置，其他頁面提供連結。
- 測試結果、commit SHA、驗收清單與開發進度留在 PR／CI，實驗報告依 [AGENTS.md](AGENTS.md) 放在 `reports/`。
  只在會影響讀者決策或操作時說明限制；不要把每項功能改寫成「哪些已驗證」。
- 文件只描述現行操作、契約與有用的設計取捨；退役入口與驗收歷程透過 Git 查閱。
  版本化量測 JSON 保留原始來源與比較條件，不把它們複製成另一份工作日誌。
- 保留 Markdown 與必要的中文內容。

## 提交與驗證

純格式、結構 refactor、行為修正分開提交。每批說明修改目的與已執行的驗證；
日常先跑受影響的測試，合併前完成必要完整檢查。`make lint` 與 `make test`
對應 Python 檢查。其餘檢查見 [CI workflow](.github/workflows/ci.yml)。
測試應能抓到有意義的錯誤，保護行為、契約或證據，不固定無關段落的排版與複製份數。

可讀性與說明原則參考 [SOLVCON STYLE.md](https://github.com/solvcon/solvcon/blob/da2315ab2d37becd7d4f2124ae6f3857f0f508a2/STYLE.md)。
本專案的實際工具與驗證範圍以本檔、`ruff.toml` 及 CI 為準。
