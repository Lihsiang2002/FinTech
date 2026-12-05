# Stage 6 統計顯著性驗證與公平基準對照實驗計畫書

> **文件目的**：本計畫書為「聽音辨勢」美股法說會多模態量化系統之**事前註冊（Pre-Registered）統計驗證藍圖**，明確界定實驗目的、待檢驗假設、現有數據與新增實驗邊界、標準計量方法與結果判讀規則，確保後續實作與報告撰寫**嚴格遵守 `AGENTS.md`，絕不走歪（零未來洩漏、零 P-Hacking、零挑選性報告）**。  
> **建立日期**：2026-12-03  
> **適用範圍**：Stage 5 樣本外預測驗證（2019–2025，$n=3{,}054$ 場）與 Stage 6 策略回測驗證（2019-01-15 至 2025-06-16，$T=1{,}614$ 交易日）  
> **預期外部 API 成本**：**USD $0.00**（完全不重跑 LLM 與 Embedding，僅以現有 OOS 預測與市場日線執行檢定）

---

## 一、核心實驗目的（Why We Run This）

前階段報告已完成 22 組策略回測與風險模型 Recall 稽核，但在嚴格學術評審與量化實務審查下，仍有五大關鍵問題尚未以**正式統計推論（t-stat / p-value / 信賴區間）**回答：

1. **策略本身是否顯著有效？**  
   主力冠軍策略（`LO_R4_M2_FullRevised`、`BN_L1_M2_Embed`）的淨報酬與 Sharpe Ratio，在修正「20 日重疊持有序列相關」與「22 選 2 多重檢定偏差」後，是否仍統計顯著大於零（非抽樣運氣）？
2. **AI 法說會語義是否真的顯著贏過純量價基準？**  
   在剝離「12% 目標波動縮放」等通用風控紅利後，加入 LLM 與 Embedding 的策略（`M2/M3`）與純量價基準（`M0/V0/S0`）相比，在 Sharpe、報酬穩定度（IC 波動率）、右側選股（Q5）與波動率預測（QLIKE / ROC-AUC）上的差距是否具統計顯著性？
3. **策略是否真的顯著贏過大盤（S\&P 500）——包含風險對齊後的大盤？**  
   扣除大盤 Beta 曝險（CAPM Jensen's $\alpha$），甚至讓 S\&P 500 自己也套用完全相同的「12% 目標波動縮放」與「真實美國國庫券無風險利率 $R_f$」後，我們的策略是否依然顯著勝出？
4. **執行時間差是否會摧毀策略顯著性？**  
   若改採無收盤執行時間差之 `Open(t=0)` 進場（自動排除 5 欄事件日收盤反應特徵），策略顯著性是否維持？
5. **評審防禦缺口同步補齊**  
   同步產出 L2-Ridge 主模型本身的標準化特徵權重歸因（取代僅用低 IC 的 LightGBM TreeSHAP 解釋報酬主模型），並針對實際交易候選池（679 筆 Top 20%）獨立核算風險模型 Recall。

---

## 二、防走歪最高紅線（Pre-Registered Guardrails）

在執行任何腳本前，全組必須共同鎖定以下 6 條紀律，**違反任一條即視同實驗無效**：

- [ ] **零 P-Hacking（事前鎖定參數）**：所有檢定參數（`seed = 42`、`Newey-West lags = 20`、`Block Bootstrap 次數 = 5,000`、`Block 長度 = 20`、`DSR 試驗數 = 22`）於執行前統一收斂至 `src/config.py`，**嚴禁看到 p 值不滿意就事後改 lag、改門檻或刪減年份**。
- [ ] **零挑選性報告（Report All Pre-Registered Tests）**：本計畫列出的所有核心檢定，無論結果是 $p < 0.01$、$p < 0.05$ 或 $p > 0.10$（不顯著），**一律完整呈現確切數值與 95% 信賴區間**，不得隱匿不顯著的檢定。
- [ ] **嚴格對齊公平基準（Apples-to-Apples）**：比較 `M2` vs. `M0` 必須在完全相同的風控與目標波動架構下比較；比較 `LO_R4` vs. 大盤必須同時提供「原版 S\&P 500」與「同規則 12% 目標波動 S\&P 500」。
- [ ] **雙口徑無風險利率透明揭露**：同時呈現「口徑 1：$R_f = 0\%$（閒置現金 0%）」與「口徑 2：$R_f = \text{3M T-Bill}$（閒置現金依 T-Bill 計息，計算真實 Excess Sharpe）」，杜絕利率口徑灌水爭議。
- [ ] **原始資料不可變**：嚴禁修改 `data/01_raw/` 既有檔案（新抓之 `^IRX` 獨立存檔於 `data/01_raw/risk_free_irx_raw.parquet`），且所有既有 `oos_predictions*.parquet` 保持唯讀。
- [ ] **寫完必測（Mandatory Testing）**：所有統計檢定函式（Newey-West、Ledoit-Wolf、DSR、Diebold-Mariano、DeLong）必須透過單元測試驗證數值正確性（白雜訊不誤判顯著、已知強訊號能穩定拒絕 $H_0$）。

---

## 三、資料與實驗盤點：現有數據 vs. 必須新跑之實驗

### 3.1 可直接沿用之現有數據（免重跑 LLM / 免重訓 20d/5d 主模型）

| 現有檔案 | 資料內容 | 本次直接用於哪些檢定？ |
| :--- | :--- | :--- |
| `data/04_features/oos_predictions.parquet` | 20d 報酬與波動 `M0`–`M3` OOS 預測（3,054 場） | 26 季 RankIC 檢定、IC 波動率收斂檢定、Q5 右側報酬差檢定、`V3` vs. 原 `M3` 波動升級檢定 |
| `data/04_features/oos_predictions_20d_shortvol.parquet` | 升級版 20d 波動 `V0`–`V3` OOS 預測 | `V3` vs. `V0` 之 Diebold-Mariano（QLIKE）與 DeLong（ROC-AUC）檢定 |
| `data/04_features/oos_predictions_5d_exp.parquet` | 升級版 5d 報酬／波動 `S0`–`S3` OOS 預測 | `S3`/`S1b` vs. `S0` 之 DM 與 DeLong 檢定、679 筆候選池內風險 Recall 檢核 |
| `data/01_raw/market_ohlcv_raw.parquet` & `macro_index_raw.parquet` | 120 檔還原日線＋`^GSPC`/`^VIX` | 透過既有 `src/13_stage6_backtest.py` 引擎重算並輸出全 22 組策略 **1,614 日淨報酬序列** |

### 3.2 必須新跑的 4 項輕量對照實驗（預計總耗時 < 5 分鐘，API 費 $0）

| 實驗編號 | 實驗名稱 | 具體實作規格 | 核心驗證目的（防堵哪個評審質疑？） |
| :--- | :--- | :--- | :--- |
| **新實驗 A**（必做） | 公平純多頭純量價基準 `LO_R4_M0` | 沿用 `LO_R4_M2_FullRevised` 相同引擎與參數，將選股改為純量價 `M0`，建立兩組對照：<br>1. `LO_R4_M0_QuantVolOnly`（用純量價 `V0`/`S0` 縮倉、**關閉** LLM 語義紅燈、開 12% 目標波動）<br>2. `LO_R4_M0_PlusSemVeto`（同上但**開啟** LLM 語義紅燈） | 剝離「12% 目標波動縮放」的通用紅利，**公平檢驗多模態語義選股與語義紅燈對主動多頭旗艦的真實增量顯著性** |
| **新實驗 B**（必做） | 風險對齊大盤基準 `SPY_VolTarget_12pct` 與 `SPY_Fixed_41pct` | 1. `SPY_VolTarget_12pct`：對 `^GSPC` 套用與 `LO_R4` **完全相同**之因果 20 日目標波動縮放 $\text{scale}_t = \text{clip}(12\%/\hat{\sigma}_{\text{SPX}, t-1}, 0.35, 1.0)$，每日曝險變動扣單邊 2 bps 成本<br>2. `SPY_Fixed_41pct`：固定持有與 `LO_R4` 相同平均曝險（40.93%）之大盤＋現金 | 檢驗 `LO_R4_M2`（1.212 Sharpe）是**真的贏過風險對齊後的大盤**，還是只靠「目標波動縮放」就能輕易達成 |
| **新實驗 C**（必做） | 真實無風險利率 $R_f$ 敏感度對照（3M T-Bill `^IRX`） | 下載 2018–2025 年 `^IRX`（13 週美債年化殖利率），轉為事前日無風險利率 $r_{f,t} = \text{IRX}_{t-1} / (100 \times 252)$；重算兩組口徑：<br>- 口徑 1（現行）：現金 0%、$R_f = 0\%$<br>- 口徑 2（真實利率）：閒置現金依 $r_{f,t}$ 計息，以超額報酬 $(r_{p,t} - r_{f,t})$ 計算 Excess Sharpe 與 CAPM Alpha | 徹底堵死「2022–2025 美債利率高達 4%–5%，用 $R_f = 0\%$ 會灌水低波動策略 Sharpe」之質疑 |
| **新實驗 D**（選配／建議做） | 無執行時間差進場對照（`Open(t=0)` 進場） | 使用既有 `Open(t=0)` 標籤（嚴格剔除 5 欄 `event_day_close_only` 收盤特徵），重訓 20d `M0`/`M2` Ridge（Walk-Forward 僅數秒）並跑 `BN_L1_M2` 與 `LO_R4_M2` 之日頻回測與顯著性檢定 | 化解業界評審「16:00 才算完收盤特徵卻在 16:00 收盤價成交」的實務執行質疑 |

---

## 四、標準實驗流程（Step-by-Step Pipeline）

```text
Step 0: 事前鎖定統計參數於 src/config.py (STAT_CFG)
   ↓
Step 1: 擷取 ^IRX 無風險利率 + 產出全策略日頻淨報酬面板（含既有 22 組 + 新實驗 A/B/C/D）
   ↓    [Fail-Fast 檢核：1,614 交易日完全對齊、零 NaN/Inf、與既有指標誤差 < 1e-6]
Step 2: 執行「維度一：策略與模型本身顯著性」檢定
   ↓
Step 3: 執行「維度二：贏過純量價基準 (M0/V0/S0) 增量顯著性」檢定
   ↓
Step 4: 執行「維度三：贏過大盤 (S&P 500 & Vol-Targeted SPY) 顯著性」檢定
   ↓
Step 5: 補齊評審防禦診斷（L2-Ridge 標準化係數、679 筆候選池風險 Recall、檢定力分析）
   ↓
Step 6: 執行單元測試 (tests/test_stage6_stat_sig.py) + 產出 JSON / Markdown / 視覺化圖表
```

### Step 0：參數集中鎖定（Single Source of Truth）
於 `src/config.py` 新增 `StatSigSettings`（`STAT_CFG`）：
- `random_seed = 42`
- `newey_west_lags = 20`（對應 20 交易日重疊持有視窗）
- `bootstrap_iters = 5000`
- `bootstrap_block_len = 20`（Stationary / Circular Block Bootstrap 區塊長度，保留時間序列相關性）
- `dsr_n_trials = 22`（誠實反映 Stage 6 實際回測的策略總組數；另附敏感度 $N_{\text{trials}} \in \{10, 22, 40\}$）
- `alpha_levels = (0.10, 0.05, 0.01)`

### Step 1：產出全策略日頻淨報酬對齊面板
- 不破壞原有 `src/13_stage6_backtest.py` 邏輯，透過呼叫其現有函式匯出所有既有策略及**新實驗 A、B**之日頻淨報酬序列（`date_str` 索引，2019-01-15 至 2025-06-16）。
- **Fail-Fast 驗證斷言**：
  1. 重新計算的 `LO_R4_M2_FullRevised` 與 `BN_L1_M2_Embed` 之 Sharpe、年化報酬與 MDD，必須與 `outputs/stage6_backtest_metrics.json` 完全一致（容忍誤差 $< 10^{-6}$）。
  2. 所有策略與 `^GSPC`、`^IRX` 日期索引 100% 一致，零缺失值與 `Inf`。
  3. 額外構建 **Portable Alpha Overlay 組合**：`Overlay_SPX_Plus_BN_L1 = r_spx + r_BN_L1_M2`（實測將零 Beta 純 Alpha 疊加大盤之實戰效益）。

### Step 2：維度一——策略與模型「本身顯著性」檢定

| 編號 | 檢定對象 | 統計方法 | 虛無假設 $H_0$ | 輸出欄位 |
| :--- | :--- | :--- | :--- | :--- |
| **T1-1** | `LO_R4_M2`、`BN_L1_M2`、`BN_R4_M2`、`LO_L1_M2`（口徑 1 & 2） | **Newey-West HAC 均值 t 檢定**（`lags=20`） | $H_0: \mathbb{E}[r_t - r_{f,t}] \le 0$ | 年化均值、NW t-stat、雙尾/單尾 p-value |
| **T1-2** | 同上 | **Lo (2002) 調整 Sharpe SE** ＋ **Stationary Block Bootstrap 95% CI**（5,000 次） | $H_0: \text{SR} \le 0$ | Net Sharpe、Lo SE、Lo p-value、Bootstrap 95% CI |
| **T1-3** | `LO_R4_M2`、`BN_L1_M2`（代入 $N_{\text{trials}} = 22$） | **Deflated Sharpe Ratio（DSR）**（考量偏態 $\gamma_3$、峰態 $\gamma_4$ 與多重檢定次數） | $H_0: \text{真實 SR 經 22 組挑選校正後} \le 0$ | Skew、Kurtosis、預期最大隨機 SR、DSR 顯著機率 |
| **T1-4** | `LO_R4_M2`（592 筆）、`BN_L1_M2`（679 筆）單筆交易 | **二項檢定（勝率）** ＋ **Date-Clustered SE 均值檢定** | $H_0: \text{WinRate} \le 50\%$；$H_0: \bar{r}_{\text{trade}} \le 0$ | 勝率 p-value、單筆均報、Clustered t-stat / p-value |
| **T1-5** | 20d 報酬模型 `M0`–`M3`（26 季橫斷面 RankIC） | **Newey-West t 檢定（lags=2 季）** ＋ **Wilcoxon 符號秩檢定** | $H_0: \text{Mean}(\text{RankIC}) \le 0$ | 季均 IC、ICIR、NW t-stat / p-value、Wilcoxon p-value |

### Step 3：維度二——「贏過純量價基準（`M0`/`V0`/`S0`）」增量顯著性檢定

| 編號 | 配對比較（多模態 vs. 純量價基準） | 統計方法 | 驗證重點 |
| :--- | :--- | :--- | :--- |
| **T2-1** | `BN_L1_M2_Embed` vs. `BN_L0_M0_Quant` | **Ledoit-Wolf (2008) 循環區塊抽樣 Sharpe 差值檢定** ＋ **日報酬差 NW t 檢定** | 市場中性架構下，純語義選股的淨增量顯著性 |
| **T2-2** | `LO_L1_M2_Embed` vs. `LO_L0_M0_Quant` | 同上 | 純多頭純選股架構下，語義選股的淨增量顯著性 |
| **T2-3** | `LO_R4_M2_FullRevised` vs. **`LO_R4_M0_QuantVolOnly`**（及 `LO_R4_M0_PlusSemVeto`）【新實驗 A】 | **Ledoit-Wolf Sharpe 差值檢定** ＋ **日報酬差 NW t 檢定** ＋ **MDD 差值 Bootstrap** | 剝離 12% 目標波動後，檢驗語義選股＋語義紅燈之獨立淨增量 |
| **T2-4** | 20d 報酬模型 `M2` / `M3` vs. `M0`（26 季 RankIC 與 Q5 右側組） | **配對季度 RankIC 差值 t 檢定** ＋ **IC 變異數下降 Bootstrap 檢定** ＋ **Q5 報酬差 Date-Clustered t 檢定** | 同時檢驗「均值提升」、「波動收斂（ICIR +44%）」與「右側抓強股（+1.69% vs. +1.21%）」三項機制 |
| **T2-5** | 波動率模型：`V3` vs. `V0`（語義增量）；`V3` vs. 原 `M3`（13 項短週期特徵增量）；`S3` vs. `S0` | **Diebold-Mariano (DM) QLIKE 損失差值檢定（HAC SE）** ＋ **DeLong (1988) 配對 ROC-AUC 差值檢定** | 誠實量化波動模型升級的顯著來源：短週期量價特徵 vs. 法說會語義特徵 |

### Step 4：維度三——「贏過大盤（S\&P 500）」超額顯著性檢定

| 編號 | 配對比較（策略 vs. 大盤基準） | 統計方法 | 驗證重點 |
| :--- | :--- | :--- | :--- |
| **T3-1** | `LO_R4_M2_FullRevised` vs. `S&P 500 B&H`（口徑 1 & 2） | **CAPM Jensen's $\alpha$ 迴歸（NW SE）** ＋ **Ledoit-Wolf Sharpe 差值檢定** ＋ **MDD 差值 Bootstrap** | 扣除 0.286 Beta 後之純超額 $\alpha$、Sharpe 領先（+0.463）與 MDD 腰斬是否顯著 |
| **T3-2** | `LO_R4_M2_FullRevised` vs. **`SPY_VolTarget_12pct`** & **`SPY_Fixed_41pct`**【新實驗 B】 | **Ledoit-Wolf Sharpe 差值檢定** ＋ **日報酬差 NW t 檢定** ＋ **CAPM $\alpha$ 檢定** | **最核心公平檢定**：大盤也做 12% 目標波動控管後，我們是否依然顯著打敗大盤？ |
| **T3-3** | **Portable Alpha 疊加組（`100% SPX + 100% BN_L1_M2`）** vs. `S&P 500 B&H` | **Information Ratio（IR）NW t 檢定** ＋ **Ledoit-Wolf Sharpe 差值檢定** | 驗證市場中性純 Alpha 疊加大盤後，能否顯著增厚總報酬與夏普比率 |
| **T3-4** | `BN_L1_M2_Embed` & `BN_R4_M2_FullRevised` 之 CAPM 迴歸 | $r_{p,t} - r_{f,t} = \alpha + \beta (r_{\text{SPX},t} - r_{f,t}) + \varepsilon_t$（NW SE） | 同步證明兩件事：**$\alpha$ 顯著 $> 0$** 且 **$\beta$ 統計上無法拒絕 $= 0$（嚴格市場中性）** |

### Step 5：評審防禦補強項目（低成本高價值）
1. **L2-Ridge 主模型標準化特徵係數跨折穩定性分析**：彙整 2019–2025 共 7 折訓練出的 L2-Ridge 標準化係數均值與符號一致率（取代僅用低 IC LightGBM TreeSHAP 解釋報酬主模型）。
2. **實際交易候選池（679 筆 Top 20%）之風險模型 Recall 稽核**：獨立計算在真正考慮買進的 679 筆中，`20d_V3` 與 `5d_S3` 在 `P80 / P85` 之混淆矩陣與崩盤捕捉率，回應「母體 vs. 交易池」質疑。
3. **統計檢定力分析（Statistical Power Analysis）**：計算在 $T = 6.5$ 年、策略相關係數 $\rho \approx 0.75$ 下，要讓兩策略 Sharpe 差值達到 $p < 0.05$（雙尾）所需的最小 Sharpe 差距（MDE），為任何「方向正確但短樣本未達 5% 顯著」的差值檢定提供嚴謹計量解釋。

### Step 6：強制測試與產出物（Verification & Deliverables）
- **單元測試**（`tests/test_stage6_stat_sig.py`）：
  1. 合成獨立常態白雜訊（$\mu = 0$）：驗證 Newey-West / Lo Sharpe / DSR / Ledoit-Wolf 之偽陽性行為正常且無數值錯誤；
  2. 合成已知強訊號與強自相關（AR(1)）：驗證 Newey-West SE 正確大於普通 OLS SE、DM 檢定與 DeLong 檢定可穩定偵測已知優劣模型；
  3. 端對端驗證腳本執行可重現（固定 `seed=42` 兩次執行 JSON 結果完全一致）。
- **預計產出物**：
  1. `src/16_stage6_stat_significance.py`：獨立統計顯著性驗證與新實驗 A/B/C/D 主模組；
  2. `outputs/stage6_stat_significance.json`：完整結構化檢定數據（所有 `t-stat`、`p-value`、95% CI、DSR、DM、DeLong）；
  3. `outputs/stage6_stat_significance_report.md`：供團隊與報告直接引用的中文統計顯著性稽核報告；
  4. `outputs/figures/fig_stage6_stat_significance.png`：視覺化總圖（包含：(a) 核心策略與風險對齊大盤之 Sharpe 95% Block-Bootstrap CI 森林圖；(b) CAPM Alpha 與 Ledoit-Wolf 差異顯著性摘要；(c) L2-Ridge 主模型跨折穩定特徵權重）。

---

## 五、事前鎖定之結果解讀準則（避免過度解讀或走偏）

為確保實驗跑完後團隊解讀客觀一致，事先約定以下三級解讀標準：

| 檢定結果區間 | 報告標準撰寫口徑（誠實、專業、經得起質疑） |
| :--- | :--- |
| **$p \le 0.05$（且 $|t| \ge 1.96$）**<br>（若 DSR $> 95\%$ 或 $|t| \ge 3.0$ 更佳） | 明確宣稱具**「統計顯著性（Statistically Significant）」**，同步標註雙尾 p 值與 95% 信賴區間。 |
| **$0.05 < p \le 0.10$（$1.65 \le |t| < 1.96$）** | 謹慎表述為**「邊際統計顯著（Marginally Significant at 10%）」**，搭配跨年度一致性與經濟邏輯佐證。 |
| **$p > 0.10$（不顯著）** | **絕不隱匿或事後改參數**！直接報告確切 p 值，並搭配 Step 5 的**檢定力分析（6.5 年短樣本 MDE）**誠實區分「具經濟意義與樣本外方向一致，但在 6.5 年期間尚未達 5% 統計顯著」，特別適用於高度相關策略間的小幅差值檢定（如 `V3` vs. `V0` 或 `M2` vs. `M0` 之 Sharpe 差）。 |

---

## 六、執行檢查清單（Ready-to-Run Checklist）

在動手寫程式與跑實驗前確認：
- [ ] 是否同意將 **新實驗 A（`LO_R4_M0`）**、**新實驗 B（`SPY_VolTarget_12pct` / `SPY_Fixed_41pct`）** 與 **新實驗 C（`^IRX` 真實無風險利率）** 列為必做項目？
- [ ] 是否一併執行 **新實驗 D（`Open(t=0)` 無收盤特徵進場對照）**？
- [ ] 實驗完成後，是否同步將完整統計顯著性檢定表與新圖表回填進 [team_progress_report.tex](file:///c:/Users/屈/Desktop/FinTech/team_progress_report.tex) 並重新編譯「評審防彈版 PDF」？
