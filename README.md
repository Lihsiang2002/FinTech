# 聽音辨勢（FinTech）：美股法說會多模態量化預測與回測系統

結合 **S&P 500 成分股法說會逐字稿（LLM 結構化語義 + 區段級 Embedding 跨季語義偏移）** 與 **量價／硬財報特徵**，在嚴格零未來資料洩漏（Expanding Walk-Forward + Purge Gap）架構下，建構「**20 日 PEAD 超額報酬選股** ＋ **20 日／5 日雙尺度波動率風險預警**」量化策略與回測引擎。

- **研究範圍**：120 檔 S&P 500 成分股（2016–2025），嚴格樣本外（OOS）期間 `2019–2025`（共 3,054 場法說會），其中 `2025` 年（223 場）為完全隔離 LLM 預訓練知識截止日之 **Post-Cutoff 獨立驗收集**。
- **交易執行假設**：嚴格於事件日收盤價 `Close(t=0)` 進場（排除不可參與之隔夜跳空）、持有 20 交易日、計入真實雙邊摩擦成本（個股單邊 `10 bps` ＋ SPY 對沖 `2 bps` ＋ 目標波動調倉成本），並附 `Open(t=0)` 進場對照。
- **開發與研究規範**：詳見 [`AGENTS.md`](AGENTS.md)（所有路徑與超參數皆集中於 [`src/config.py`](src/config.py)）。

---

## 一、核心 OOS 實證結果摘要（2019–2025）

| 策略 / 模型 | 核心角色 | 扣費後 Sharpe (Rf=0% / 3M T-Bill) | 年化淨報酬 | 最大回撤 MDD | 關鍵亮點 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`LO_R4_M2_FullRevised`** | 主動純多頭旗艦（M2 選股 + 雙尺度溫和縮倉 + 語義否決 + 12% 目標波動） | **1.212 / 1.098** | **+11.59%** | **-15.51%** | 勝率 58.1%、CAPM 年化 α **+6.66%**（$p=0.023$），MDD 較 S&P 500（-33.92%）腰斬 |
| **`BN_L1_M2_Embed`** | Beta-Neutral Portable Alpha（M2 多模態選股 + 事前 Beta 對沖） | **0.983 / 0.953** | **+6.95%** | **-14.55%** | 實際 Beta `+0.018`（市場中性），CAPM 年化 α **+6.52%**（$p=0.040$），較純量價基準 `BN_L0`（0.864）提升 +0.119 |
| **`20d_V3` 波動預警模型** | 20 日事後已實現波動率風險預警 | — | — | — | Top 20% 高波動 ROC-AUC **0.8428**、QLIKE `0.3941`，高極端劇震（$\ge 50\%$ RV）捕獲率 **79.2%** |
| **`5d_S3` 短週期波動模型** | 法說會首週（5 日）衝擊風險預警 | — | — | — | Top 20% 高波動 ROC-AUC **0.8158**，多模態語義對 QLIKE 具顯著改善（DM 檢定 $p=0.032$） |

---

## 二、組員閱讀導覽（從哪裡開始看）

- [`Group7_Final_Report.pdf`](Group7_Final_Report.pdf)：**最終繳交版學術研究報告**（原始檔為 [`Group7_Final_Report.tex`](Group7_Final_Report.tex)，專用精修圖由 [`src/20_generate_final_report_figures.py`](src/20_generate_final_report_figures.py) 產出至 `outputs/figures/report/`）；另有前期完整技術報告 [`final_project_report.pdf`](final_project_report.pdf)
- [`FinTech_Group7_Presentation_PPTMaster.pptx`](FinTech_Group7_Presentation_PPTMaster.pptx)：**期末口頭報告最終簡報**（另有程式自動組裝版 [`FinTech_Group7_Presentation.pptx`](FinTech_Group7_Presentation.pptx)）
- [`outputs/`](outputs/)：各階段 Markdown 審計報告（如 `stage5_results_report.md`、`stage5_extreme_vol_quant_vs_mm.md`、`stage6_backtest_report.md`、`stage6_stat_significance_report.md`）、完整指標 JSON、兩大冠軍策略逐筆交易與日頻淨值 CSV（`trades_LO_R4_M2_FullRevised.csv`、`daily_equity_LO_R4_M2_FullRevised.csv`、`trades_BN_L1_M2_Embed.csv`、`daily_equity_BN_L1_M2_Embed.csv`）以及全部高解析度圖表（[`outputs/figures/`](outputs/figures/)）

---

## 三、專案目錄結構

```text
FinTech/
├── AGENTS.md                                  # 專案最高開發與量化研究守則
├── README.md                                  # 本說明文件
├── requirements.txt                           # 鎖定版本的 Python 相依套件
├── .env.example                               # 環境變數範本（嚴禁上傳真實 .env / config.env）
├── final_project_report.pdf                   # 最終完整專案報告（原始檔為 .tex）
├── FinTech_Group7_Presentation_PPTMaster.pptx # 期末報告最終簡報（另附程式生成版 .pptx）
├── config/
│   ├── universe.json                          # 120 檔 S&P 500 研究股票池
│   ├── redact_dict.json                       # 法說會文本去識別化字典
│   └── prompts/                               # LLM 結構化抽取版本化 Prompt（v1 / v2）
├── src/                                       # Stage 0–6、個案圖表與簡報模組化腳本（參數集中於 config.py）
├── tests/                                     # 各階段 pytest 單元與整合測試
├── outputs/                                   # 審計報告 (.md)、指標 (.json)、冠軍策略交易 CSV 與圖表 (figures/)
└── data/                                      # [本機限定，已加入 .gitignore] 資料湖分層目錄
    ├── 01_raw/                # 原始逐字稿與市場行情 Parquet
    ├── 02_clean/              # 清洗與 Point-in-Time 對齊逐字稿
    ├── 03_cache/              # OpenAI Batch API 快取（約 563 MB，無需分享）
    └── 04_features/           # 建模特徵矩陣、Embedding 與 OOS 預測表
```

---

## 四、快速上手：組員本機重跑「模型訓練與回測」（免重燒 API）

本專案的 `data/`（共約 875 MB）依規範排除於 Git 之外。組員**不需要重新呼叫 Hugging Face 或付費 OpenAI API**，只要取得專案預先打包好的特徵與行情資料包（約 **86 MB**），即可在本機完整重現 Stage 5 模型訓練與 Stage 6 全部回測與統計檢定。

### Step 1：Clone 專案並建立 Python 虛擬環境
> 開發與驗證環境：`Python 3.14`（Windows PowerShell；macOS / Linux 請將啟動指令改為 `source .venv/bin/activate`）

```powershell
git clone https://github.com/Lihsiang2002/FinTech.git
cd FinTech

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2：放入團隊共享資料包（免 API 費用）
從團隊共享連結（GitHub Releases 或團隊雲端硬碟）下載資料包並解壓至專案根目錄，確認以下檔案就定位：

- **放入 `data/04_features/`**（約 74.6 MB，Stage 5 建模與 Stage 6 回測所需）：
  - `model_dataset.parquet`（2.68 MB）
  - `section_embeddings.parquet`（63.62 MB，重跑 Stage 5 訓練與 Stage 6 `Open(t=0)` 檢定之視窗內 SVD 所需）
  - `llm_features.parquet`（0.52 MB）
  - `embed_drift_features.parquet`（0.32 MB）
  - `oos_predictions.parquet`（2.50 MB）
  - `oos_predictions_20d_shortvol.parquet`（1.74 MB）
  - `oos_predictions_5d_exp.parquet`（2.38 MB）
  - `oos_predictions_pure_pv_vol.parquet`（0.86 MB，極端波動純量價對照預測）
- **放入 `data/01_raw/`**（約 11.5 MB，日頻 Mark-to-Market 回測與無風險利率檢定所需）：
  - `market_ohlcv_raw.parquet`（11.21 MB）
  - `macro_index_raw.parquet`（0.14 MB）
  - `eps_sue_raw.parquet`（0.11 MB）
  - `nyse_calendar.parquet`（0.05 MB）
  - `risk_free_irx_raw.parquet`（0.01 MB）

> **若只想重跑 Stage 6 主回測（`13` 與 `14`，不重訓 Stage 5 與 `16` 之 SVD）**：可略過 `section_embeddings.parquet`，總資料量僅約 **22.5 MB**。

### Step 3：執行模型訓練、回測與統計檢定

#### A. 重跑 Stage 5：Walk-Forward 模型訓練與消融實驗
```powershell
# 1. 主模型：20d / 10d / 5d 報酬與波動 Expanding Walk-Forward（產出 oos_predictions.parquet）
python -m src.07_train_walkforward

# 2. Stage 5 回測指標、敏感度分析與 TreeSHAP 圖表
python -m src.08_backtest_and_explain

# 3. 5 日短週期多模型訓練（產出 oos_predictions_5d_exp.parquet）
python -m src.11_train_eval_5d_models

# 4. 20 日波動模型升級版 V0–V3（產出 oos_predictions_20d_shortvol.parquet）
python -m src.12_eval_20d_shortvol_and_plots

# 5. 極端高波動預警：純量價基準 vs. 多模態對照（產出 oos_predictions_pure_pv_vol.parquet 與對照圖）
python -m src.18_eval_extreme_vol_quant_vs_mm

# 6. （選跑）產出 Stage 3 個股事件研究個案圖（QCOM / UNH）與最終報告 5 張精修主圖
python -m src.19_generate_stage3_stock_case_figure
python -m src.20_generate_final_report_figures
```

#### B. 重跑 Stage 6：三引擎回測、冠軍策略 CSV、統計顯著性檢定與風險混淆矩陣
```powershell
# 1. Stage 6 主回測（原版 L0–L3、修正版 Beta-Neutral 與 Long-Only、壓力測試與 4 份冠軍策略 CSV）
python -m src.13_stage6_backtest

# 2. 產出 Stage 6 視覺化報告圖表
python -m src.14_generate_stage6_report_figures

# 3. 事前鎖定統計顯著性檢定（Newey-West、Lo HAC、Ledoit-Wolf、Block Bootstrap、DSR；請在 15 之前執行）
python -m src.16_stage6_stat_significance

# 4. 因果風險混淆矩陣（P80/P85/P65）與 P80/P85/P90 門檻穩健性檢驗（讀取 16 產出之 JSON）
python -m src.15_stage6_risk_cm_and_sensitivity
```

#### C. 驗證自動化測試（確認重現性與零洩漏檢核通過）
```powershell
pytest tests/test_stage5_modeling.py tests/test_extreme_vol_quant_vs_mm.py tests/test_stage6_backtest.py tests/test_stage6_stat_sig.py tests/test_presentation.py -v
```

---

## 五、完整 Pipeline 腳本一覽（Stage 0–6）

| 階段 | 腳本 | 功能說明 | 是否需要外部 API / 原始逐字稿 |
| :---: | :--- | :--- | :---: |
| 共用 | [`src/config.py`](src/config.py) | 單一事實來源設定檔（路徑、特徵群組、模型超參數、策略參數） | 否 |
| 共用 | [`src/io_utils.py`](src/io_utils.py) | 原子寫檔與 Parquet I/O 工具 | 否 |
| Stage 0 | [`src/00_probe_dataset.py`](src/00_probe_dataset.py) | Hugging Face 逐字稿品質探勘與股票池篩選 | 是（HF） |
| Stage 1 | [`src/01_etl_transcripts.py`](src/01_etl_transcripts.py)、[`src/02_etl_market_sue.py`](src/02_etl_market_sue.py) | 逐字稿、個股還原日 K、大盤/VIX、EPS SUE 與 NYSE 日曆擷取 | 是（HF / yfinance） |
| Stage 2 | [`src/03_clean_and_align.py`](src/03_clean_and_align.py) | Prepared/Q&A 切分、增強去識別化與嚴格 Point-in-Time 對齊 | 是（`01_raw` 逐字稿） |
| Stage 3 | [`src/04_llm_extract.py`](src/04_llm_extract.py)、[`src/05_embed_drift.py`](src/05_embed_drift.py) | OpenAI Batch API 結構化語義抽取與區段級 Embedding 跨季偏移 | **是（付費 OpenAI API）** |
| Stage 4 | [`src/06_build_features.py`](src/06_build_features.py) | 多模態特徵工程與嚴格可交易事後標籤建置 | 是（`02_clean` + `04_features`） |
| Stage 5 | [`src/07_train_walkforward.py`](src/07_train_walkforward.py) ～ [`src/12_eval_20d_shortvol_and_plots.py`](src/12_eval_20d_shortvol_and_plots.py)、[`src/18_eval_extreme_vol_quant_vs_mm.py`](src/18_eval_extreme_vol_quant_vs_mm.py) | Expanding Walk-Forward 雙任務建模、消融實驗、5d/20d 升級、極端波動純量價 vs. 多模態對照與 TreeSHAP | **否（僅需共享資料包）** |
| Stage 6 | [`src/13_stage6_backtest.py`](src/13_stage6_backtest.py) ～ [`src/16_stage6_stat_significance.py`](src/16_stage6_stat_significance.py) | 三引擎 Portable Alpha / Long-Only 回測、冠軍策略交易與淨值 CSV 匯出、風險混淆矩陣與統計顯著性檢定 | **否（僅需共享資料包）** |
| 圖表與簡報 | [`src/19_generate_stage3_stock_case_figure.py`](src/19_generate_stage3_stock_case_figure.py)、[`src/20_generate_final_report_figures.py`](src/20_generate_final_report_figures.py)、[`src/17_build_presentation.py`](src/17_build_presentation.py) | Stage 3 個股個案圖（QCOM / UNH）、最終報告 5 張精修主圖（`outputs/figures/report/`）與期末報告 PPTX 自動組裝 | **否（僅需共享資料包／圖表）** |

> 若需從 Stage 0–3 完整重跑資料擷取，請先複製 [`.env.example`](.env.example) 為 `.env`（或 `config.env`）並填入對應金鑰；**`.env` 與 `*.env` 已由 [`.gitignore`](.gitignore) 排除，嚴禁強制上傳至 Git。**

---

## 六、協作與安全提醒

1. **修改參數前請改 [`src/config.py`](src/config.py)**，避免在腳本內硬編碼。
2. **嚴禁將 `config.env`、`.env`、`.venv/` 或 `data/` 強制加入 Git**。
3. 新增實驗或調整策略前，請務必閱讀 [`AGENTS.md`](AGENTS.md) 確認符合零未來資料洩漏、Purge Gap 與 2025 Post-Cutoff 獨立驗證紀律。
