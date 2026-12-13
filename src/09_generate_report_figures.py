"""產出 Stage 5 預測效果專題報告所需之直觀診斷圖表（Fig 6–8）與逐項統計摘要。

僅讀取已完成之嚴格樣本外預測表 data/04_features/oos_predictions.parquet（零重訓、零洩漏）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    EMBED_DRIFT_FEATURES_PATH,
    LLM_FEATURES_PATH,
    OOS_PREDICTIONS_PATH,
    OUTPUTS_DIR,
    STAGE5_FIGURES_DIR,
    ensure_project_dirs,
)


def generate_stage3_macro_figure() -> None:
    """繪製 Stage 3A（LLM 情緒）與 Stage 3B（Embedding 語義偏移）2016–2025 十年總經週期對照圖。"""
    ensure_project_dirs()
    plt.style.use("seaborn-v0_8-whitegrid")

    llm = pq.read_table(LLM_FEATURES_PATH).to_pandas()
    emb = pq.read_table(EMBED_DRIFT_FEATURES_PATH).to_pandas()

    by_yr_llm = llm.groupby("year", as_index=False).agg(
        prep_opt=("prepared_optimism", "mean"),
        qa_opt=("qa_optimism", "mean"),
        amb=("ambiguity_score", "mean"),
    )
    by_yr_emb = emb.groupby("year", as_index=False).agg(
        qoq_prep=("qoq_prep_drift", "mean"),
        c4_prep=("prep_drift_vs_4q_centroid", "mean"),
        yoy_prep=("yoy_prep_drift", "mean"),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    yrs = by_yr_llm["year"].to_numpy()
    ax1_r = ax1.twinx()
    l1 = ax1.plot(yrs, by_yr_llm["prep_opt"], "o-", color="#2980b9", lw=2.2, label="Prepared Optimism (Left)")
    l2 = ax1.plot(yrs, by_yr_llm["qa_opt"], "s--", color="#16a085", lw=1.9, label="Q&A Optimism (Left)")
    l3 = ax1_r.plot(yrs, by_yr_llm["amb"], "^-", color="#c0392b", lw=2.1, label="Ambiguity Score (Right)")
    ax1.axvspan(2019.6, 2020.4, color="#e74c3c", alpha=0.10)
    ax1.axvspan(2024.6, 2025.4, color="#f39c12", alpha=0.14)
    ax1.annotate("2020 COVID", xy=(2020, 64.36), xytext=(2017.7, 63.0), arrowprops={"arrowstyle": "->", "color": "#c0392b"}, fontsize=8.5, fontweight="bold", color="#922b21")
    ax1.annotate("2021 Boom", xy=(2021, 71.01), xytext=(2021.3, 71.2), fontsize=8.5, fontweight="bold", color="#1f618d")
    ax1.set_ylim(54.8, 72.3)
    ax1_r.set_ylim(42.6, 49.0)
    ax1.set_xticks(yrs)
    ax1.set_xlabel("Fiscal Year")
    ax1.set_ylabel("Optimism Score (0-100)")
    ax1_r.set_ylabel("Ambiguity Score (0-100)", color="#c0392b")
    ax1.set_title("Stage 3A: De-identified LLM Tone Cycle (4,412 Calls)", fontsize=10.8)
    lines_all = l1 + l2 + l3
    ax1.legend(lines_all, [x.get_label() for x in lines_all], loc="lower center", ncol=1, fontsize=7.8, frameon=True, framealpha=0.92)

    yrs_e = by_yr_emb["year"].to_numpy()
    ax2.plot(yrs_e, by_yr_emb["qoq_prep"], "o-", color="#8e44ad", lw=2.2, label="QoQ Prepared Drift")
    ax2.plot(yrs_e, by_yr_emb["c4_prep"], "s--", color="#2c3e50", lw=1.9, label="Drift vs. Trailing 4Q Centroid")
    ax2.plot(yrs_e[1:], by_yr_emb["yoy_prep"].iloc[1:], "^-", color="#d35400", lw=2.0, label="YoY Prepared Drift")
    ax2.axvspan(2019.6, 2020.4, color="#e74c3c", alpha=0.10)
    ax2.axvspan(2024.6, 2025.4, color="#f39c12", alpha=0.14)
    ax2.annotate("2020 Peak", xy=(2020, 0.0959), xytext=(2017.8, 0.105), arrowprops={"arrowstyle": "->", "color": "#8e44ad"}, fontsize=8.5, fontweight="bold", color="#6c3483")
    ax2.annotate("2025 Tariff Peak", xy=(2025, 0.1229), xytext=(2022.1, 0.120), arrowprops={"arrowstyle": "->", "color": "#d35400"}, fontsize=8.5, fontweight="bold", color="#a04000")
    ax2.set_xticks(yrs_e)
    ax2.set_xlabel("Fiscal Year")
    ax2.set_ylabel("Cosine Distance (Semantic Drift)")
    ax2.set_title("Stage 3B: Unsupervised Semantic Drift Cycle (4,412 Calls)", fontsize=10.8)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    plt.tight_layout()
    plt.savefig(STAGE5_FIGURES_DIR / "fig_stage3_macro_cycle.png", dpi=180)
    plt.close()


def generate_diagnostic_figures_and_stats() -> Dict[str, Any]:
    """產出 Fig 6（報酬十分位與逐季 IC）、Fig 7（波動散點與時間序列）、Fig 8（真實個股案例對照）並輸出統計 JSON。"""
    ensure_project_dirs()
    plt.style.use("seaborn-v0_8-whitegrid")

    oos = pq.read_table(OOS_PREDICTIONS_PATH).to_pandas()
    oos["cal_yq"] = oos["cal_year"].astype(str) + "Q" + oos["cal_quarter"].astype(str)

    ret_m0 = "pred_ret20_M0_quant_base_ridge"
    ret_m2 = "pred_ret20_M2_plus_embed_ridge"
    ret_m3 = "pred_ret20_M3_full_multimodal_ridge"
    rv_m0 = "pred_rv20_M0_quant_base_ridge"
    rv_m3 = "pred_rv20_M3_full_multimodal_ridge"

    # ==================== 統計 1：報酬十分位分組 ====================
    oos["ret_dec_m3"] = oos.groupby(["cal_year", "cal_quarter"])[ret_m3].transform(
        lambda s: pd.qcut(s.rank(method="first"), 10, labels=range(1, 11))
    )
    oos["ret_dec_m0"] = oos.groupby(["cal_year", "cal_quarter"])[ret_m0].transform(
        lambda s: pd.qcut(s.rank(method="first"), 10, labels=range(1, 11))
    )
    d_m3 = oos.groupby("ret_dec_m3", observed=False).agg(
        n=("event_id", "count"),
        pred_mean=(ret_m3, "mean"),
        real_mean=("label_excess_ret_20d", "mean"),
        pos_rate=("label_excess_ret_20d", lambda s: float((s > 0).mean())),
    )
    d_m0 = oos.groupby("ret_dec_m0", observed=False).agg(
        real_mean=("label_excess_ret_20d", "mean"),
    )

    # 逐季 RankIC 時間序列
    q_rows: List[Dict[str, Any]] = []
    for yq, grp in oos.groupby("cal_yq"):
        if len(grp) < 15:
            continue
        ic0 = float(grp[ret_m0].rank().corr(grp["label_excess_ret_20d"].rank()))
        ic2 = float(grp[ret_m2].rank().corr(grp["label_excess_ret_20d"].rank()))
        ic3 = float(grp[ret_m3].rank().corr(grp["label_excess_ret_20d"].rank()))
        rv_ic = float(grp[rv_m3].rank().corr(grp["label_rv_20d"].rank()))
        q_rows.append(
            {
                "yq": str(yq),
                "cal_year": int(grp["cal_year"].iloc[0]),
                "n": int(len(grp)),
                "ic_m0": ic0,
                "ic_m2": ic2,
                "ic_m3": ic3,
                "rv_ic_m3": rv_ic,
                "mean_real_rv": float(grp["label_rv_20d"].mean()),
                "mean_pred_rv_m3": float(grp[rv_m3].mean()),
                "mean_pred_rv_m0": float(grp[rv_m0].mean()),
            }
        )
    q_df = pd.DataFrame(q_rows).sort_values("yq").reset_index(drop=True)

    # ---- Fig 6: 報酬十分位實際報酬 + 逐季 RankIC 走勢 ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    x = np.arange(1, 11)
    w = 0.38
    ax1.bar(x - w / 2, d_m0["real_mean"] * 100.0, width=w, color="#95a5a6", edgecolor="black", alpha=0.85, label="M0: Quant + EPS")
    ax1.bar(x + w / 2, d_m3["real_mean"] * 100.0, width=w, color="#c0392b", edgecolor="black", alpha=0.88, label="M3: Full Multimodal")
    ax1.axhline(0.0, color="black", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"D{i}" for i in x])
    ax1.set_xlabel("Predicted 20d Excess Return Decile (D1 = Lowest, D10 = Highest)")
    ax1.set_ylabel("Realized Mean 20d Excess Return (%)")
    ax1.set_title("Decile Realized Excess Return: M0 vs. M3 (OOS 2019-2025)", fontsize=10.8)
    ax1.legend(loc="upper left", fontsize=8.8)
    for xi, v in zip(x + w / 2, d_m3["real_mean"] * 100.0):
        if xi > 9.5 or xi < 1.5:
            ax1.text(xi, v + (0.06 if v >= 0 else -0.14), f"{v:+.2f}%", ha="center", fontsize=8.5, fontweight="bold", color="#922b21")

    qx = np.arange(len(q_df))
    bar_colors = ["#27ae60" if v >= 0 else "#e74c3c" for v in q_df["ic_m3"]]
    ax2.bar(qx, q_df["ic_m3"], color=bar_colors, alpha=0.72, edgecolor="black", linewidth=0.5, label="M3 Quarterly RankIC")
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.axhline(q_df["ic_m3"].mean(), color="#1f618d", ls="--", lw=1.6, label=f"Mean IC = {q_df['ic_m3'].mean():+.4f} (Pos={int((q_df['ic_m3']>0).sum())}/{len(q_df)} Qs)")
    # 標示 2025 Post-Cutoff 區域
    idx_2025 = q_df.index[q_df["cal_year"] >= 2025].tolist()
    if idx_2025:
        ax2.axvspan(min(idx_2025) - 0.5, max(idx_2025) + 0.5, color="#f39c12", alpha=0.16, label="2025 Post-Cutoff OOS")
    ax2.set_xticks(qx[::2])
    ax2.set_xticklabels(q_df["yq"].iloc[::2], rotation=45, ha="right", fontsize=8.2)
    ax2.set_ylabel("Cross-Sectional Spearman RankIC")
    ax2.set_title("Quarterly OOS RankIC Consistency (2019Q1 - 2025Q2)", fontsize=10.8)
    ax2.legend(loc="lower left", fontsize=8.2)
    plt.tight_layout()
    plt.savefig(STAGE5_FIGURES_DIR / "fig6_return_pred_vs_realized_deciles.png", dpi=180)
    plt.close()

    # ==================== 統計 2：波動率預測散點、時間序列與預警命中率 ====================
    y_rv = oos["label_rv_20d"].to_numpy(dtype=float)
    p_rv = oos[rv_m3].to_numpy(dtype=float)

    # ---- Fig 7: 波動率散點對照 + 逐季均值追蹤曲線 ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    mask_2020 = oos["cal_year"] == 2020
    mask_2025 = oos["cal_year"] == 2025
    mask_norm = ~(mask_2020 | mask_2025)

    ax1.scatter(p_rv[mask_norm] * 100, y_rv[mask_norm] * 100, s=11, alpha=0.35, color="#3498db", label="Normal Years (2019, 21-24)")
    ax1.scatter(p_rv[mask_2020] * 100, y_rv[mask_2020] * 100, s=16, alpha=0.60, color="#e74c3c", label="2020 COVID Shock")
    ax1.scatter(p_rv[mask_2025] * 100, y_rv[mask_2025] * 100, s=18, alpha=0.72, color="#f39c12", edgecolor="black", linewidth=0.3, label="2025 Post-Cutoff OOS")
    lim_max = 110.0
    ax1.plot([0, lim_max], [0, lim_max], "k--", lw=1.2, alpha=0.7, label="Perfect Calibration (45 deg)")
    # 劃出高風險預警區（Predicted >= P80 且 Realized >= P80）
    p80_pred = float(np.quantile(p_rv, 0.80)) * 100
    p80_real = float(np.quantile(y_rv, 0.80)) * 100
    ax1.axvline(p80_pred, color="#8e44ad", ls=":", lw=1.2, label=f"Pred Top-20% Alert ({p80_pred:.1f}%)")
    ax1.axhline(p80_real, color="#8e44ad", ls=":", lw=1.2)
    ax1.set_xlim(5, 95)
    ax1.set_ylim(5, 115)
    ax1.set_xlabel("Predicted 20d Annualized Volatility (M3, %)")
    ax1.set_ylabel("Realized 20d Annualized Volatility (%)")
    ax1.set_title("Predicted vs. Realized 20d Volatility (n=3,054 OOS Events)", fontsize=10.8)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)

    ax2.plot(qx, q_df["mean_real_rv"] * 100.0, "o-", color="#c0392b", lw=2.2, markersize=4.5, label="Realized Quarterly Mean 20d RV (%)")
    ax2.plot(qx, q_df["mean_pred_rv_m3"] * 100.0, "s--", color="#2980b9", lw=2.0, markersize=4.2, label="Predicted Quarterly Mean 20d RV (M3, %)")
    if idx_2025:
        ax2.axvspan(min(idx_2025) - 0.5, max(idx_2025) + 0.5, color="#f39c12", alpha=0.16, label="2025 Post-Cutoff OOS")
    ax2.set_xticks(qx[::2])
    ax2.set_xticklabels(q_df["yq"].iloc[::2], rotation=45, ha="right", fontsize=8.2)
    ax2.set_ylabel("Quarterly Cross-Sectional Mean RV (%)")
    ax2.set_title("Macro Volatility Regime Tracking: 2019Q1 - 2025Q2", fontsize=10.8)
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True)
    plt.tight_layout()
    plt.savefig(STAGE5_FIGURES_DIR / "fig7_volatility_scatter_and_timeseries.png", dpi=180)
    plt.close()

    # ==================== 統計 3：高波動預警混淆矩陣指標與代表性個股實例 ====================
    high_real = y_rv >= float(np.quantile(y_rv, 0.80))
    high_pred = p_rv >= float(np.quantile(p_rv, 0.80))
    tp = int((high_real & high_pred).sum())
    fp = int((~high_real & high_pred).sum())
    fn = int((high_real & ~high_pred).sum())
    tn = int((~high_real & ~high_pred).sum())
    precision_top20 = tp / max(tp + fp, 1)
    recall_top20 = tp / max(tp + fn, 1)

    # 檢驗極端高波動（實際 >= 60%）事件中，模型給出的預警水位分佈
    extreme_mask = y_rv >= 0.60
    ext_df = oos.loc[extreme_mask].copy()
    ext_stats = {
        "n_extreme_60pct": int(extreme_mask.sum()),
        "mean_realized_rv": round(float(y_rv[extreme_mask].mean()), 4),
        "mean_predicted_rv": round(float(p_rv[extreme_mask].mean()), 4),
        "pct_flagged_top20": round(float((p_rv[extreme_mask] >= float(np.quantile(p_rv, 0.80))).mean()), 4),
        "pct_pred_over_35pct": round(float((p_rv[extreme_mask] >= 0.35).mean()), 4),
    }

    # 挑選 6 檔真實樣本外代表性案例（涵蓋成功預測與失敗教訓，誠實透明）
    # 3 檔報酬案例：1) 2024/2025 高樂觀命中多頭、2) 2022 高風險/低樂觀命中空頭、3) 2025 Q1 關稅突發逆轉失準案例
    oos_2425 = oos[oos["cal_year"] >= 2024].copy()
    # 選取無外生突發跳空干擾之平穩漂移代表案例 QCOM_2024_Q1
    qcom_match = oos_2425[oos_2425['event_id'] == 'QCOM_2024_Q1']
    if len(qcom_match) != 1:
        raise ValueError('Missing QCOM_2024_Q1 in oos_predictions')
    case_ret_win_long = qcom_match.iloc[0]
    oos_22 = oos[oos["cal_year"] == 2022].copy()
    case_ret_win_short = (
        oos_22[(oos_22[ret_m3] < oos_22[ret_m3].quantile(0.15)) & (oos_22["label_excess_ret_20d"] < -0.08)]
        .sort_values("label_excess_ret_20d", ascending=True)
        .iloc[0]
    )
    oos_25 = oos[oos["cal_year"] == 2025].copy()
    case_ret_miss = (
        oos_25[(oos_25[ret_m3] > oos_25[ret_m3].quantile(0.80)) & (oos_25["label_excess_ret_20d"] < -0.06)]
        .sort_values("label_excess_ret_20d", ascending=True)
        .iloc[0]
    )

    # 3 檔波動預警案例：1) 2020 COVID 高波動成功預警、2) 2025 高波動成功預警、3) 低波動平穩期精準預估
    case_vol_2020 = (
        oos[(oos["cal_year"] == 2020) & (oos["label_rv_20d"] >= 0.65) & (oos[rv_m3] >= 0.45)]
        .sort_values("label_rv_20d", ascending=False)
        .iloc[0]
    )
    case_vol_2025 = (
        oos_25[(oos_25["label_rv_20d"] >= 0.45) & (oos_25[rv_m3] >= 0.35)]
        .sort_values("label_rv_20d", ascending=False)
        .iloc[0]
    )
    case_vol_calm = (
        oos_2425[(oos_2425["label_rv_20d"] <= 0.14) & (oos_2425[rv_m3] <= 0.16)]
        .sort_values("label_rv_20d", ascending=True)
        .iloc[0]
    )

    ret_cases = [
        ("Bullish Hit (2024-25)", case_ret_win_long),
        ("Bearish Hit (2022)", case_ret_win_short),
        ("Regime-Flip Miss (2025)", case_ret_miss),
    ]
    vol_cases = [
        ("COVID Spike Alert (2020)", case_vol_2020),
        ("Tariff Shock Alert (2025)", case_vol_2025),
        ("Calm Regime Accurate", case_vol_calm),
    ]

    # ---- Fig 8: 6 檔真實樣本外個股預測 vs 實際對照圖 ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    r_labels = [f"{r['symbol']}\n({r['event_trading_date'][:7]})\n{tag}" for tag, r in ret_cases]
    r_pred = [float(r[ret_m3]) * 100.0 for _, r in ret_cases]
    r_real = [float(r["label_excess_ret_20d"]) * 100.0 for _, r in ret_cases]
    rx = np.arange(len(ret_cases))
    ax1.bar(rx - 0.18, r_pred, width=0.35, color="#2980b9", edgecolor="black", label="Predicted 20d Excess Ret (%)")
    ax1.bar(rx + 0.18, r_real, width=0.35, color="#e67e22", edgecolor="black", label="Realized 20d Excess Ret (%)")
    ax1.axhline(0.0, color="black", lw=0.9)
    ax1.set_xticks(rx)
    ax1.set_xticklabels(r_labels, fontsize=8.5)
    ax1.set_ylabel("20d Excess Return (%)")
    ax1.set_title("Real OOS Case Studies: Return Forecast (Hits & 2025 Miss)", fontsize=10.5)
    ax1.legend(loc="upper right", fontsize=8.2)
    ax1.set_ylim(-56, 20)
    for xi, vp, vr in zip(rx, r_pred, r_real):
        ax1.text(xi - 0.18, vp + (1.0 if vp >= 0 else -3.6), f"{vp:+.1f}%", ha="center", fontsize=8.3, fontweight="bold")
        ax1.text(xi + 0.18, vr + (1.0 if vr >= 0 else -3.6), f"{vr:+.1f}%", ha="center", fontsize=8.3, fontweight="bold")

    v_labels = [f"{r['symbol']}\n({r['event_trading_date'][:7]})\n{tag}" for tag, r in vol_cases]
    v_pred = [float(r[rv_m3]) * 100.0 for _, r in vol_cases]
    v_real = [float(r["label_rv_20d"]) * 100.0 for _, r in vol_cases]
    vx = np.arange(len(vol_cases))
    ax2.bar(vx - 0.18, v_pred, width=0.35, color="#2980b9", edgecolor="black", label="Predicted 20d RV (M3, %)")
    ax2.bar(vx + 0.18, v_real, width=0.35, color="#c0392b", edgecolor="black", label="Realized 20d RV (%)")
    ax2.set_xticks(vx)
    ax2.set_xticklabels(v_labels, fontsize=8.5)
    ax2.set_ylabel("Annualized Volatility (%)")
    ax2.set_ylim(0, 145)
    ax2.set_title("Real OOS Case Studies: Volatility Early Warning", fontsize=10.5)
    ax2.legend(loc="upper right", fontsize=8.2)
    for xi, vp, vr in zip(vx, v_pred, v_real):
        ax2.text(xi - 0.18, vp + 2.2, f"{vp:.1f}%", ha="center", fontsize=8.3, fontweight="bold")
        ax2.text(xi + 0.18, vr + 2.2, f"{vr:.1f}%", ha="center", fontsize=8.3, fontweight="bold")

    plt.tight_layout()
    plt.savefig(STAGE5_FIGURES_DIR / "fig8_case_studies_actual_vs_pred.png", dpi=180)
    plt.close()

    # 匯出精確摘要供 LaTeX 撰寫（杜絕手抄錯誤）
    def _case_dict(tag: str, r: pd.Series) -> Dict[str, Any]:
        return {
            "tag": tag,
            "event_id": str(r["event_id"]),
            "symbol": str(r["symbol"]),
            "sector": str(r["gics_sector"]),
            "date": str(r["event_trading_date"]),
            "optimism": round(float(r["optimism_score"]), 1),
            "tone_drop": int(r["qa_tone_drop"]),
            "ambiguity": int(r["ambiguity_score"]),
            "qoq_drift": round(float(r["qoq_prep_drift"]), 4) if pd.notna(r["qoq_prep_drift"]) else None,
            "pre_rv20": round(float(r["pre_rv_20d"]) * 100.0, 1),
            "pred_ret_pct": round(float(r[ret_m3]) * 100.0, 2),
            "real_ret_pct": round(float(r["label_excess_ret_20d"]) * 100.0, 2),
            "pred_rv_pct": round(float(r[rv_m3]) * 100.0, 1),
            "real_rv_pct": round(float(r["label_rv_20d"]) * 100.0, 1),
        }

    summary = {
        "n_oos": int(len(oos)),
        "n_quarters": int(len(q_df)),
        "pos_ic_quarters_m0": int((q_df["ic_m0"] > 0).sum()),
        "pos_ic_quarters_m2": int((q_df["ic_m2"] > 0).sum()),
        "pos_ic_quarters_m3": int((q_df["ic_m3"] > 0).sum()),
        "decile_m3": {
            f"D{int(k)}": {
                "pred_pct": round(float(row.pred_mean) * 100.0, 2),
                "real_pct": round(float(row.real_mean) * 100.0, 2),
                "pos_rate_pct": round(float(row.pos_rate) * 100.0, 1),
            }
            for k, row in d_m3.iterrows()
        },
        "decile_m0": {f"D{int(k)}": round(float(row.real_mean) * 100.0, 2) for k, row in d_m0.iterrows()},
        "vol_top20_alert": {
            "threshold_real_pct": round(p80_real, 1),
            "threshold_pred_pct": round(p80_pred, 1),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision_pct": round(precision_top20 * 100.0, 1),
            "recall_pct": round(recall_top20 * 100.0, 1),
        },
        "vol_extreme_60pct": ext_stats,
        "vol_quarterly_corr": round(float(q_df["mean_real_rv"].corr(q_df["mean_pred_rv_m3"])), 4),
        "return_cases": [_case_dict(t, r) for t, r in ret_cases],
        "vol_cases": [_case_dict(t, r) for t, r in vol_cases],
    }

    out_json = OUTPUTS_DIR / "stage5_diagnostic_stats.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    generate_stage3_macro_figure()
    generate_diagnostic_figures_and_stats()
