"""極端波動劇震捕捉（Extreme Volatility Shock Capture）純價量 vs. 量化基準 vs. 多模態公平對照實驗。

嚴格遵守 AGENTS.md：
1. 零未來資料洩漏：嚴格沿用日曆年 Expanding Walk-Forward（2019–2025，n=3,054）、硬性 Purge Gap（5d=5 交易日、20d=20 交易日）與視窗內前處理器。
2. 補齊嚴格純價量基準（P0：僅含市場 OHLCV / VIX / SPX 價量微結構，排除 EPS SUE、法說會字數與所有語義特徵），並與專案既有量化基準（M0 / S0 / V0）及全多模態模型（M3 / S3 / V3）在完全一致模型架構與 OOS 樣本上公平對照。
3. 產出可重現預測表、指標 JSON/Markdown 摘要與高解析度比較圖表，絕不更動簡報原檔。
"""

from __future__ import annotations

import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    ABLATION_SETS_PURE_PV,
    EXTREME_VOL_SENSITIVITY_THRESHOLD,
    EXTREME_VOL_SHOCK_THRESHOLD,
    FEATURE_GROUPS,
    FIG_EXTREME_VOL_QUANT_VS_MM,
    FIG_REP3_VOL_COMPARE_WITH_QUANT,
    KEY_META_COLUMNS,
    LABEL_COLUMNS,
    MODEL_CFG,
    MODEL_DATASET_PATH,
    OOS_PREDICTIONS_20D_SV_PATH,
    OOS_PREDICTIONS_5D_PATH,
    OOS_PREDICTIONS_PATH,
    OOS_PREDICTIONS_PURE_PV_VOL_PATH,
    STAGE5_EXTREME_VOL_COMPARE_JSON,
    STAGE5_EXTREME_VOL_COMPARE_MD,
    ensure_project_dirs,
)
from src.io_utils import atomic_write_parquet

wf_mod = importlib.import_module("src.07_train_walkforward")
bt_mod = importlib.import_module("src.08_backtest_and_explain")
ev5_mod = importlib.import_module("src.10_evaluate_5d_horizon")
exp5_mod = importlib.import_module("src.11_train_eval_5d_models")
sv20_mod = importlib.import_module("src.12_eval_20d_shortvol_and_plots")


def resolve_pure_pv_features(ablation_name: str) -> List[str]:
    """解析嚴格純價量特徵清單並執行防洩漏與非語義檢核。"""
    groups = ABLATION_SETS_PURE_PV[ablation_name]
    cols: List[str] = []
    for g in groups:
        cols.extend(FEATURE_GROUPS[g])
    wf_mod.assert_no_leakage_columns(cols)
    forbidden_groups = ("hard_event", "llm_sentiment", "embed_drift", "interactions", "short_mm_pre", "short_mm_event")
    forbidden_cols = {c for g in forbidden_groups for c in FEATURE_GROUPS[g]}
    overlap = sorted(set(cols) & forbidden_cols)
    if overlap:
        raise ValueError(f"純價量特徵集不應包含非價量欄位：{overlap}")
    return cols


def run_orig_vol_walkforward(
    df: pd.DataFrame,
    folds: Sequence[Any],
    feature_cols: Sequence[str],
    target_log_rv_col: str,
) -> Dict[str, np.ndarray]:
    """沿用原始 Stage 5 波動率規格（Ridge(15) + LightGBM + 50/50 Ens + Jensen 校正）執行 Walk-Forward。"""
    wf_mod.assert_no_leakage_columns(feature_cols)
    n = len(df)
    preds = {k: np.full(n, np.nan, dtype=np.float64) for k in ("ridge", "lgb", "ens")}

    def _exp_jensen(pred_log: np.ndarray, resid: np.ndarray) -> np.ndarray:
        adj = float(np.clip(np.var(resid, ddof=1), 0.0, 0.25))
        return np.exp(pred_log + 0.5 * adj)

    for fold in folds:
        tr, te = fold.train_idx, fold.test_idx
        pre = wf_mod.InWindowPreprocessor(use_embed_svd=False)
        X_tr_tree, X_tr_lin = pre.fit_transform(df.iloc[tr][list(feature_cols)])
        X_te_tree, X_te_lin = pre.transform(df.iloc[te][list(feature_cols)])
        y_tr = df.iloc[tr][target_log_rv_col].to_numpy(dtype=np.float64)

        m_r = Ridge(alpha=MODEL_CFG.ridge_vol_alpha, random_state=MODEL_CFG.random_seed)
        m_r.fit(X_tr_lin, y_tr)
        p_r = _exp_jensen(m_r.predict(X_te_lin), y_tr - m_r.predict(X_tr_lin))

        m_l = lgb.LGBMRegressor(**MODEL_CFG.lgb_vol_params)
        m_l.fit(X_tr_tree, y_tr)
        p_l = _exp_jensen(m_l.predict(X_te_tree), y_tr - m_l.predict(X_tr_tree))

        preds["ridge"][te] = p_r
        preds["lgb"][te] = p_l
        preds["ens"][te] = 0.50 * p_l + 0.50 * p_r

    return preds


def _eval_model_entry(
    df: pd.DataFrame,
    pred_col: str,
    real_col: str,
    label: str,
) -> Dict[str, Any]:
    """統一計算極端波動捕捉（>=60% 與 >=50% 敏感度）與整體波動預警指標（QLIKE / ROC-AUC / RankIC）。"""
    cap60 = ev5_mod.compute_extreme_vol_capture(
        df, pred_col, real_col, extreme_threshold=EXTREME_VOL_SHOCK_THRESHOLD
    )
    cap50 = ev5_mod.compute_extreme_vol_capture(
        df, pred_col, real_col, extreme_threshold=EXTREME_VOL_SENSITIVITY_THRESHOLD
    )
    vol_m = bt_mod.evaluate_volatility_predictions(df, pred_col, real_col)
    n60 = int(cap60["n_extreme"])
    hits60 = int(round(cap60["pct_flagged_top20"] * n60))
    return {
        "label": label,
        "pred_col": pred_col,
        "real_col": real_col,
        "n_extreme_60": n60,
        "hits_60": hits60,
        "capture_60_pct": round(float(cap60["pct_flagged_top20"] * 100.0), 2),
        "alert_60_pct": round(float(cap60["mean_predicted_rv"] * 100.0), 2),
        "mean_realized_60_pct": round(float(cap60["mean_realized_rv"] * 100.0), 2),
        "capture_50_pct": round(float(cap50["pct_flagged_top20"] * 100.0), 2),
        "alert_50_pct": round(float(cap50["mean_predicted_rv"] * 100.0), 2),
        "roc_auc": round(float(vol_m["high_vol_roc_auc"]), 4),
        "qlike": round(float(vol_m["qlike"]), 4),
        "rank_ic": round(float(vol_m["rank_ic"]), 4),
    }


def plot_extreme_vol_quant_vs_mm(metrics: Dict[str, Any], out_path: Path) -> None:
    """產出專題圖表：極端劇震捕捉（RV>=60%）純價量 vs. 量化基準 vs. 多模態（5d 與 20d）。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(
        1, 2, figsize=(16.2, 5.7), dpi=200, gridspec_kw={"width_ratios": [1.0, 1.42]}
    )
    fig.patch.set_facecolor("white")

    c_pv = "#5D6D7E"      # Pure Price-Vol Only (P0)
    c_quant = "#D68910"   # Quant + Hard Event (M0 / S0 / V0)
    c_mm = "#1F618D"      # Full Multimodal (M3 / S3 / V3)
    c_naive = "#B03A2E"   # Naive Historical RV reference
    pill_box = dict(facecolor="white", edgecolor=c_naive, alpha=0.95, boxstyle="round,pad=0.22", lw=0.9)

    # ---- Panel (a): 5d Extreme Shock Capture (RV >= 60%, n=108) ----
    ax = axes[0]
    m5 = metrics["horizon_5d"]
    groups_5d = [
        ("5d Before\n(Base Features, Ens)", m5["before_pure_pv"], m5["before_quant_m0"], m5["before_mm_m3"]),
        ("5d After\n(+ShortVol, Ens Vol)", m5["after_pure_pv"], m5["after_quant_s0"], m5["after_mm_s3"]),
    ]
    x5 = np.arange(len(groups_5d)) * 1.15
    w = 0.27

    for idx, (tier_label, color, offset) in enumerate(
        (
            ("Pure Price-Vol Only (P0)", c_pv, -w),
            ("Quant + Hard Event (M0 / S0 / V0)", c_quant, 0.0),
            ("Full Multimodal (M3 / S3 / V3)", c_mm, w),
        )
    ):
        vals = [g[idx + 1]["capture_60_pct"] for g in groups_5d]
        alerts = [g[idx + 1]["alert_60_pct"] for g in groups_5d]
        hits = [f"{g[idx + 1]['hits_60']}/{g[idx + 1]['n_extreme_60']}" for g in groups_5d]
        bars = ax.bar(x5 + offset, vals, width=w * 0.90, color=color, edgecolor="white", linewidth=0.9, label=tier_label)
        for j, bar in enumerate(bars):
            cx = bar.get_x() + bar.get_width() / 2.0
            ax.text(
                cx,
                vals[j] + 1.3,
                f"{vals[j]:.1f}%\n(RV {alerts[j]:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold" if j == 1 else "normal",
                color="#1C2833",
            )
            ax.text(
                cx,
                34.0,
                hits[j],
                ha="center",
                va="center",
                fontsize=8.0,
                color="white",
                fontweight="bold",
            )

    naive_5d = m5["naive_pre_rv_20d"]["capture_60_pct"]
    ax.axhline(naive_5d, color=c_naive, ls="--", lw=1.4, label="Naive Pre-20d RV Baseline", zorder=4)
    ax.text(
        float(np.mean(x5)),
        naive_5d,
        f"Naive Pre-20d RV: {naive_5d:.1f}%",
        ha="center",
        va="center",
        fontsize=7.8,
        color=c_naive,
        fontweight="bold",
        bbox=pill_box,
        zorder=5,
    )
    ax.set_ylim(0, 105)
    ax.set_xticks(x5)
    ax.set_xticklabels([g[0] for g in groups_5d], fontsize=9.2)
    ax.set_ylabel("Extreme Shock (RV >= 60%) Flagged in Top-20% (%)", fontsize=9.2)
    ax.set_title("(a) 5-Day Horizon Extreme Shock Capture (n = 108)", fontsize=10.8, fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ---- Panel (b): 20d Extreme Shock Capture (RV >= 60%, n=98) ----
    ax = axes[1]
    m20 = metrics["horizon_20d"]
    groups_20d = [
        ("20d Before\n(Base, Ridge)", m20["before_pure_pv"], m20["before_quant_m0"], m20["before_mm_m3"]),
        ("20d After (+ShortVol)\n(Ens Vol, Slide 10)", m20["after_ens_pure_pv"], m20["after_ens_quant_v0"], m20["after_ens_mm_v3"]),
        ("20d After (+ShortVol)\n(Ridge TS-CV, Best AUC)", m20["after_rcv_pure_pv"], m20["after_rcv_quant_v0"], m20["after_rcv_mm_v3"]),
    ]
    x20 = np.arange(len(groups_20d)) * 1.22
    w20 = 0.28

    for idx, (color, offset) in enumerate(((c_pv, -w20), (c_quant, 0.0), (c_mm, w20))):
        vals = [g[idx + 1]["capture_60_pct"] for g in groups_20d]
        alerts = [g[idx + 1]["alert_60_pct"] for g in groups_20d]
        hits = [f"{g[idx + 1]['hits_60']}/{g[idx + 1]['n_extreme_60']}" for g in groups_20d]
        bars = ax.bar(x20 + offset, vals, width=w20 * 0.90, color=color, edgecolor="white", linewidth=0.9)
        for j, bar in enumerate(bars):
            cx = bar.get_x() + bar.get_width() / 2.0
            ax.text(
                cx,
                vals[j] + 1.3,
                f"{vals[j]:.1f}%\n(RV {alerts[j]:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold" if j >= 1 else "normal",
                color="#1C2833",
            )
            ax.text(
                cx,
                30.0,
                hits[j],
                ha="center",
                va="center",
                fontsize=7.6,
                color="white",
                fontweight="bold",
            )

    naive_20d = m20["naive_pre_rv_20d"]["capture_60_pct"]
    ax.axhline(naive_20d, color=c_naive, ls="--", lw=1.4, zorder=4)
    ax.text(
        float((x20[0] + x20[1]) / 2.0),
        naive_20d,
        f"Naive Pre-20d RV: {naive_20d:.1f}%",
        ha="center",
        va="center",
        fontsize=7.8,
        color=c_naive,
        fontweight="bold",
        bbox=pill_box,
        zorder=5,
    )
    ax.set_ylim(0, 105)
    ax.set_xticks(x20)
    ax.set_xticklabels([g[0] for g in groups_20d], fontsize=8.9)
    ax.set_ylabel("Extreme Shock (RV >= 60%) Flagged in Top-20% (%)", fontsize=9.2)
    ax.set_title("(b) 20-Day Horizon Extreme Shock Capture (n = 98)", fontsize=10.8, fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=4,
        frameon=True,
        framealpha=0.95,
        fontsize=8.9,
    )
    fig.suptitle(
        "Extreme Volatility Shock Capture (Realized RV >= 60%): Pure Price-Volume vs. Quant Base vs. Multimodal (OOS 2019–2025)",
        fontsize=11.8,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        0.005,
        "Note: Top annotation shows Capture Rate % and (Mean Predicted Alert RV %); white label inside bar shows exact extreme shocks flagged / total extreme shocks.",
        ha="center",
        fontsize=8.2,
        color="#555555",
        style="italic",
    )
    plt.tight_layout(rect=(0.0, 0.03, 1.0, 0.90), pad=1.3)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_slide10_3panel_with_quant(
    oos_5d: pd.DataFrame,
    oos_20d_sv: pd.DataFrame,
    oos_pv: pd.DataFrame,
    metrics: Dict[str, Any],
    out_path: Path,
) -> None:
    """產出與簡報第 10 頁完全同版型之三子圖升級版（在子圖 (b) 與 (c) 補齊純價量基準對照）。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.0), dpi=180, gridspec_kw={"width_ratios": [1.0, 1.0, 1.35]})
    fig.patch.set_facecolor("white")

    # (a) Decile Calibration: 5d S3 vs 20d V3 (and Pure PV realized overlay)
    ax = axes[0]
    for df_sub, pcol, rcol, label, col, mk, lw, ls_r, show_pred in (
        (oos_5d, "p5vol_S3_full_5d_ens_vol", "label_rv_5d", "5d S3 Multi", "#2E86AB", "o", 2.1, "-", True),
        (oos_pv, "pv5_after_ens_vol", "label_rv_5d", "5d P0 Pure PV", "#5DADE2", "^", 1.5, ":", False),
        (oos_20d_sv, "p20vol_V3_full_20d_sv_ens_vol", "label_rv_20d", "20d V3 Multi", "#C0392B", "s", 2.1, "-", True),
        (oos_pv, "pv20_after_ens_vol", "label_rv_20d", "20d P0 Pure PV", "#E59866", "d", 1.5, ":", False),
    ):
        tmp = df_sub[[pcol, rcol]].dropna().copy()
        tmp["dec"] = pd.qcut(tmp[pcol].rank(method="first"), 10, labels=range(1, 11))
        g = tmp.groupby("dec", observed=False).mean() * 100.0
        decs = np.arange(1, 11)
        ax.plot(decs, g[rcol], f"{mk}{ls_r}", color=col, lw=lw, ms=4.5, label=f"{label} Realized")
        if show_pred:
            ax.plot(decs, g[pcol], f"{mk}--", color=col, lw=1.3, ms=3.8, alpha=0.6, label=f"{label} Predicted")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Predicted Volatility Decile (1=Calm, 10=Extreme)", fontsize=8.4)
    ax.set_ylabel("Annualized Realized Volatility (%)", fontsize=8.6)
    ax.set_title("(a) Volatility Decile Calibration: 5d vs. 20d", fontsize=10.0, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.0)
    ax.grid(alpha=0.25)

    # (b) High-Volatility Top-20% Warning ROC Curves (Pure PV + Quant S0/V0 + Multi S3/V3)
    ax = axes[1]
    for df_sub, pcol, rcol, name, col, ls in (
        (oos_pv, "pv5_after_ens_vol", "label_rv_5d", "5d P0 Pure PV", "#7F8C8D", ":"),
        (oos_5d, "p5vol_S0_quant_5d_ridge_cv", "label_rv_5d", "5d S0 Quant", "#5DADE2", "--"),
        (oos_5d, "p5vol_S3_full_5d_ens_vol", "label_rv_5d", "5d S3 Full Ens", "#2E86AB", "-"),
        (oos_pv, "pv20_after_ridge_cv", "label_rv_20d", "20d P0 Pure PV", "#AF7AC5", ":"),
        (oos_20d_sv, "p20vol_V0_quant_20d_sv_ridge_cv", "label_rv_20d", "20d V0 Quant", "#E59866", "--"),
        (oos_20d_sv, "p20vol_V3_full_20d_sv_ridge_cv", "label_rv_20d", "20d V3 Full", "#C0392B", "-"),
    ):
        yt = df_sub[rcol].to_numpy(dtype=float)
        yp = df_sub[pcol].to_numpy(dtype=float)
        ybin = (yt >= np.quantile(yt, 0.80)).astype(int)
        fpr, tpr, _ = roc_curve(ybin, yp)
        auc = bt_mod.evaluate_volatility_predictions(df_sub, pcol, rcol)["high_vol_roc_auc"]
        ax.plot(fpr, tpr, color=col, ls=ls, lw=1.8, label=f"{name} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#AAAAAA", ls=":", lw=1.0)
    ax.set_xlabel("False Positive Rate", fontsize=8.6)
    ax.set_ylabel("True Positive Rate", fontsize=8.6)
    ax.set_title("(b) Top-20% High-Vol Early Warning ROC", fontsize=10.0, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.9)
    ax.grid(alpha=0.25)

    # (c) Extreme Shock (>=60% RV) Capture: Pure Price-Vol vs Quant vs Multimodal
    ax = axes[2]
    m5 = metrics["horizon_5d"]
    m20 = metrics["horizon_20d"]
    clusters = [
        ("5d Before\n(Base)", m5["before_pure_pv"], m5["before_quant_m0"], m5["before_mm_m3"], "#2E86AB"),
        ("5d After\n(+ShortVol)", m5["after_pure_pv"], m5["after_quant_s0"], m5["after_mm_s3"], "#2E86AB"),
        ("20d Before\n(Base)", m20["before_pure_pv"], m20["before_quant_m0"], m20["before_mm_m3"], "#C0392B"),
        ("20d After\n(+ShortVol)", m20["after_ens_pure_pv"], m20["after_ens_quant_v0"], m20["after_ens_mm_v3"], "#C0392B"),
    ]
    xc = np.arange(len(clusters))
    w = 0.25

    pv_vals = [c[1]["capture_60_pct"] for c in clusters]
    q_vals = [c[2]["capture_60_pct"] for c in clusters]
    mm_vals = [c[3]["capture_60_pct"] for c in clusters]
    mm_colors = [c[4] for c in clusters]

    b_pv = ax.bar(xc - w, pv_vals, width=w * 0.92, color="#6C7A89", edgecolor="white", label="Pure Price-Vol (P0)")
    b_q = ax.bar(xc, q_vals, width=w * 0.92, color="#E09F3E", edgecolor="white", label="Quant+Hard (M0/S0/V0)")
    b_mm = ax.bar(xc + w, mm_vals, width=w * 0.92, color=mm_colors, edgecolor="white", label="Multi (5d Blue / 20d Red)")

    for bars, vals, bold in ((b_pv, pv_vals, False), (b_q, q_vals, False), (b_mm, mm_vals, True)):
        for i, bar in enumerate(bars):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                vals[i] + 1.0,
                f"{vals[i]:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold" if (bold or i in (1, 3)) else "normal",
                color="#1C2833",
            )

    ax.axvline(1.5, color="#CCCCCC", ls="--", lw=1.0)
    pill_c = dict(facecolor="white", edgecolor="#7B241C", alpha=0.94, boxstyle="round,pad=0.16", lw=0.8)
    ax.hlines(m5["naive_pre_rv_20d"]["capture_60_pct"], -0.45, 1.45, colors="#7B241C", linestyles=":", lw=1.3, label="Naive Pre-20d RV", zorder=4)
    ax.hlines(m20["naive_pre_rv_20d"]["capture_60_pct"], 1.55, 3.45, colors="#7B241C", linestyles=":", lw=1.3, zorder=4)
    ax.text(0.5, m5["naive_pre_rv_20d"]["capture_60_pct"], f"Naive: {m5['naive_pre_rv_20d']['capture_60_pct']:.1f}%", ha="center", va="center", fontsize=6.6, color="#7B241C", fontweight="bold", bbox=pill_c, zorder=5)
    ax.text(2.5, m20["naive_pre_rv_20d"]["capture_60_pct"], f"Naive: {m20['naive_pre_rv_20d']['capture_60_pct']:.1f}%", ha="center", va="center", fontsize=6.6, color="#7B241C", fontweight="bold", bbox=pill_c, zorder=5)

    ax.set_ylim(0, 102)
    ax.set_xticks(xc)
    ax.set_xticklabels([c[0] for c in clusters], fontsize=8.2)
    ax.set_ylabel("Extreme Shock (RV >= 60%) Flagged in Top-20% (%)", fontsize=8.2)
    ax.set_title("(c) Extreme Shock Capture: Pure PV vs. Quant vs. Multimodal", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=6.7)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(pad=1.3)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_comparison_report(m: Dict[str, Any], md_path: Path) -> None:
    """輸出純價量 vs. 量化基準 vs. 多模態極端波動捕捉完整對照表（Markdown）。"""
    lines: List[str] = [
        "# 極端波動劇震捕捉（RV >= 60%）：純價量 vs. 量化基準 vs. 多模態對照實驗",
        "",
        f"- **產出時間 (UTC)**：`{m['generated_at_utc']}`",
        f"- **嚴格 OOS 樣本**：`2019–2025` 共 `{m['oos_n_events']:,}` 場（5d 硬性 Purge 5d、20d 硬性 Purge 20d）。",
        f"- **純價量基準特徵數**：Before `P0_pure_pv_base` = `{m['feature_counts']['P0_pure_pv_base']}` 維；After `P0_pure_pv_sv` = `{m['feature_counts']['P0_pure_pv_sv']}` 維（零 EPS SUE、零字數、零語義）。",
        "",
        "## 一、5 日視窗（Post-Event 5d，極端劇震 RV >= 60% 共 108 場）",
        "",
        "| 組別 | 捕捉率 (>=60% RV) | 命中場次 | 平均預警波動 | 捕捉率 (>=50% RV) | Top-20% ROC-AUC | QLIKE (越低越佳) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key in (
        "naive_pre_rv_20d",
        "before_pure_pv",
        "before_quant_m0",
        "before_mm_m3",
        "after_pure_pv",
        "after_quant_s0",
        "after_mm_s3",
    ):
        e = m["horizon_5d"][key]
        lines.append(
            f"| {e['label']} | **{e['capture_60_pct']:.1f}%** | {e['hits_60']}/{e['n_extreme_60']} | "
            f"{e['alert_60_pct']:.1f}% | {e['capture_50_pct']:.1f}% | {e['roc_auc']:.4f} | {e['qlike']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 二、20 日視窗（Post-Event 20d，極端劇震 RV >= 60% 共 98 場）",
            "",
            "| 組別 | 捕捉率 (>=60% RV) | 命中場次 | 平均預警波動 | 捕捉率 (>=50% RV) | Top-20% ROC-AUC | QLIKE (越低越佳) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for key in (
        "naive_pre_rv_20d",
        "before_pure_pv",
        "before_quant_m0",
        "before_mm_m3",
        "after_ens_pure_pv",
        "after_ens_quant_v0",
        "after_ens_mm_v3",
        "after_rcv_pure_pv",
        "after_rcv_quant_v0",
        "after_rcv_mm_v3",
    ):
        e = m["horizon_20d"][key]
        lines.append(
            f"| {e['label']} | **{e['capture_60_pct']:.1f}%** | {e['hits_60']}/{e['n_extreme_60']} | "
            f"{e['alert_60_pct']:.1f}% | {e['capture_50_pct']:.1f}% | {e['roc_auc']:.4f} | {e['qlike']:.4f} |"
        )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


def run_extreme_vol_quant_vs_mm_experiment() -> Dict[str, Any]:
    """執行嚴格純價量 Walk-Forward 實驗、整合既有 OOS 預測並產出對照圖表與報告。"""
    ensure_project_dirs()
    df = pq.read_table(MODEL_DATASET_PATH).to_pandas()
    df = df.sort_values(["event_trading_date", "symbol", "event_id"]).reset_index(drop=True)
    prep_mat, qa_mat = wf_mod.load_aligned_embedding_matrices(df["event_id"].astype(str).tolist())

    folds_5d = wf_mod.generate_walkforward_folds(df, horizon_days=5)
    folds_20d = wf_mod.generate_walkforward_folds(df, horizon_days=20)

    pv_base_cols = resolve_pure_pv_features("P0_pure_pv_base")
    pv_sv_cols = resolve_pure_pv_features("P0_pure_pv_sv")

    print(f"[PurePV] 啟動嚴格純價量波動率 Walk-Forward（Base={len(pv_base_cols)} 維, +ShortVol={len(pv_sv_cols)} 維）...")
    pv5_before = run_orig_vol_walkforward(df, folds_5d, pv_base_cols, "label_log_rv_5d")
    pv20_before = run_orig_vol_walkforward(df, folds_20d, pv_base_cols, "label_log_rv_20d")
    pv5_after, _ = exp5_mod.run_5d_vol_multimodel_walkforward(
        df, folds_5d, pv_sv_cols, "label_log_rv_5d", False, prep_mat, qa_mat
    )
    _, pv20_after, _ = sv20_mod.run_20d_sv_walkforward(
        df, folds_20d, pv_sv_cols, False, prep_mat, qa_mat
    )

    out_cols = {
        "pv5_before_ridge": pv5_before["ridge"],
        "pv5_before_lgb": pv5_before["lgb"],
        "pv5_before_ens": pv5_before["ens"],
        "pv5_after_ridge_cv": pv5_after["ridge_cv"],
        "pv5_after_ens_vol": pv5_after["ens_vol"],
        "pv20_before_ridge": pv20_before["ridge"],
        "pv20_before_lgb": pv20_before["lgb"],
        "pv20_before_ens": pv20_before["ens"],
        "pv20_after_ridge_cv": pv20_after["ridge_cv"],
        "pv20_after_ens_vol": pv20_after["ens_vol"],
    }
    keep_cols = [*KEY_META_COLUMNS, "pre_rv_5d", "pre_rv_20d", *LABEL_COLUMNS]
    oos_pv = pd.concat([df[keep_cols], pd.DataFrame(out_cols, index=df.index)], axis=1)
    ev_dt = pd.to_datetime(oos_pv["event_trading_date"])
    oos_pv["cal_year"] = ev_dt.dt.year
    oos_pv["cal_quarter"] = ev_dt.dt.quarter
    oos_pv = oos_pv[oos_pv["cal_year"].isin(MODEL_CFG.oos_test_years)].reset_index(drop=True)

    pred_cols = list(out_cols.keys())
    assert not oos_pv[pred_cols].isna().any().any(), "純價量 OOS 預測存在 NaN！"
    assert np.isfinite(oos_pv[pred_cols].to_numpy(dtype=float)).all(), "純價量 OOS 預測存在 Inf！"
    atomic_write_parquet(oos_pv, OOS_PREDICTIONS_PURE_PV_VOL_PATH)

    oos_orig = pq.read_table(OOS_PREDICTIONS_PATH).to_pandas()
    oos_5d = pq.read_table(OOS_PREDICTIONS_5D_PATH).to_pandas()
    oos_20d_sv = pq.read_table(OOS_PREDICTIONS_20D_SV_PATH).to_pandas()

    assert (oos_pv["event_id"].values == oos_orig["event_id"].values).all(), "與 oos_predictions event_id 未對齊！"
    assert (oos_pv["event_id"].values == oos_5d["event_id"].values).all(), "與 oos_predictions_5d event_id 未對齊！"
    assert (oos_pv["event_id"].values == oos_20d_sv["event_id"].values).all(), "與 oos_predictions_20d_sv event_id 未對齊！"

    metrics: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "oos_n_events": int(len(oos_pv)),
        "extreme_threshold_rv": EXTREME_VOL_SHOCK_THRESHOLD,
        "sensitivity_threshold_rv": EXTREME_VOL_SENSITIVITY_THRESHOLD,
        "feature_counts": {
            "P0_pure_pv_base": len(pv_base_cols),
            "P0_pure_pv_sv": len(pv_sv_cols),
        },
        "horizon_5d": {
            "naive_pre_rv_20d": _eval_model_entry(oos_pv, "pre_rv_20d", "label_rv_5d", "5d Naive Pre-20d RV"),
            "before_pure_pv": _eval_model_entry(oos_pv, "pv5_before_ens", "label_rv_5d", "5d Before Pure Price-Vol (P0, Ens)"),
            "before_quant_m0": _eval_model_entry(oos_orig, "pred_rv5_M0_quant_base_ens", "label_rv_5d", "5d Before Quant+Hard (M0, Ens)"),
            "before_mm_m3": _eval_model_entry(oos_orig, "pred_rv5_M3_full_multimodal_ens", "label_rv_5d", "5d Before Multimodal (M3, Ens)"),
            "after_pure_pv": _eval_model_entry(oos_pv, "pv5_after_ens_vol", "label_rv_5d", "5d After Pure Price-Vol (P0+SV, Ens Vol)"),
            "after_quant_s0": _eval_model_entry(oos_5d, "p5vol_S0_quant_5d_ens_vol", "label_rv_5d", "5d After Quant+Hard (S0, Ens Vol)"),
            "after_mm_s3": _eval_model_entry(oos_5d, "p5vol_S3_full_5d_ens_vol", "label_rv_5d", "5d After Multimodal (S3, Ens Vol)"),
        },
        "horizon_20d": {
            "naive_pre_rv_20d": _eval_model_entry(oos_pv, "pre_rv_20d", "label_rv_20d", "20d Naive Pre-20d RV"),
            "before_pure_pv": _eval_model_entry(oos_pv, "pv20_before_ridge", "label_rv_20d", "20d Before Pure Price-Vol (P0, Ridge)"),
            "before_quant_m0": _eval_model_entry(oos_orig, "pred_rv20_M0_quant_base_ridge", "label_rv_20d", "20d Before Quant+Hard (M0, Ridge)"),
            "before_mm_m3": _eval_model_entry(oos_orig, "pred_rv20_M3_full_multimodal_ridge", "label_rv_20d", "20d Before Multimodal (M3, Ridge)"),
            "after_ens_pure_pv": _eval_model_entry(oos_pv, "pv20_after_ens_vol", "label_rv_20d", "20d After Pure Price-Vol (P0+SV, Ens Vol)"),
            "after_ens_quant_v0": _eval_model_entry(oos_20d_sv, "p20vol_V0_quant_20d_sv_ens_vol", "label_rv_20d", "20d After Quant+Hard (V0, Ens Vol)"),
            "after_ens_mm_v3": _eval_model_entry(oos_20d_sv, "p20vol_V3_full_20d_sv_ens_vol", "label_rv_20d", "20d After Multimodal (V3, Ens Vol)"),
            "after_rcv_pure_pv": _eval_model_entry(oos_pv, "pv20_after_ridge_cv", "label_rv_20d", "20d After Pure Price-Vol (P0+SV, Ridge TS-CV)"),
            "after_rcv_quant_v0": _eval_model_entry(oos_20d_sv, "p20vol_V0_quant_20d_sv_ridge_cv", "label_rv_20d", "20d After Quant+Hard (V0, Ridge TS-CV)"),
            "after_rcv_mm_v3": _eval_model_entry(oos_20d_sv, "p20vol_V3_full_20d_sv_ridge_cv", "label_rv_20d", "20d After Multimodal (V3, Ridge TS-CV)"),
        },
    }

    STAGE5_EXTREME_VOL_COMPARE_JSON.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_comparison_report(metrics, STAGE5_EXTREME_VOL_COMPARE_MD)
    plot_extreme_vol_quant_vs_mm(metrics, FIG_EXTREME_VOL_QUANT_VS_MM)
    plot_slide10_3panel_with_quant(oos_5d, oos_20d_sv, oos_pv, metrics, FIG_REP3_VOL_COMPARE_WITH_QUANT)

    print(f"[PurePV] 指標 JSON：{STAGE5_EXTREME_VOL_COMPARE_JSON}")
    print(f"[PurePV] 對照報告 MD：{STAGE5_EXTREME_VOL_COMPARE_MD}")
    print(f"[PurePV] 專題圖表：{FIG_EXTREME_VOL_QUANT_VS_MM}")
    print(f"[PurePV] 簡報第 10 頁三子圖升級版：{FIG_REP3_VOL_COMPARE_WITH_QUANT}")
    return metrics


if __name__ == "__main__":
    run_extreme_vol_quant_vs_mm_experiment()
