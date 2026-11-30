"""20 日預測模型納入短週期波動特徵驗證與 5d vs. 20d 報告視覺化圖表生成。

嚴格遵守 AGENTS.md：
1. 20 日驗證採嚴格日曆年 Expanding Walk-Forward（2019–2025），硬性 20 日 Purge Gap。
2. 與原始 20d 基準（M0–M3）採完全相同測試折、前處理器與模型口徑進行公平對照（V0–V3）。
3. 產出 20d 升級指標 JSON/Markdown 及 3 張高解析度 5d vs. 20d 視覺化比較圖供 LaTeX 報告引用。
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
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    ABLATION_SETS,
    ABLATION_SETS_20D_SV,
    CLOSE_ONLY_FEATURE_GROUPS,
    FEATURE_GROUPS,
    KEY_META_COLUMNS,
    LABEL_COLUMNS,
    MODEL_5D_CFG,
    MODEL_CFG,
    MODEL_DATASET_PATH,
    OOS_PREDICTIONS_20D_SV_PATH,
    OOS_PREDICTIONS_5D_PATH,
    OOS_PREDICTIONS_PATH,
    QUANT_CFG,
    STAGE5_20D_SV_METRICS_JSON,
    STAGE5_20D_SV_REPORT_MD,
    STAGE5_FIGURES_DIR,
    ensure_project_dirs,
)
from src.io_utils import atomic_write_parquet

wf_mod = importlib.import_module("src.07_train_walkforward")
bt_mod = importlib.import_module("src.08_backtest_and_explain")
ev5_mod = importlib.import_module("src.10_evaluate_5d_horizon")
exp5_mod = importlib.import_module("src.11_train_eval_5d_models")


def resolve_20d_sv_features(ablation_name: str, exclude_close_only: bool = False) -> List[str]:
    """解析 20d + 短週期波動特徵消融清單並執行防洩漏檢查。"""
    groups = ABLATION_SETS_20D_SV[ablation_name]
    cols: List[str] = []
    for g in groups:
        if exclude_close_only and g in CLOSE_ONLY_FEATURE_GROUPS:
            continue
        cols.extend(FEATURE_GROUPS[g])
    wf_mod.assert_no_leakage_columns(cols)
    return cols


def run_20d_sv_walkforward(
    df: pd.DataFrame,
    folds_20d: Sequence[Any],
    feature_cols: Sequence[str],
    use_embed_svd: bool,
    prep_mat: np.ndarray,
    qa_mat: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any]]:
    """執行 20d 雙任務（超額報酬＋已實現波動率）Expanding Walk-Forward，與原 20d 基準完全對齊。"""
    wf_mod.assert_no_leakage_columns(feature_cols)
    n = len(df)
    ret_preds = {
        k: np.full(n, np.nan, dtype=np.float64)
        for k in ("ridge", "ridge_cv", "lgb", "xgb", "ens")
    }
    vol_preds = {
        k: np.full(n, np.nan, dtype=np.float64)
        for k in ("ridge", "ridge_cv", "lgb", "xgb", "ens_orig", "ens_vol")
    }
    ret_alphas: List[float] = []
    vol_alphas: List[float] = []

    def _exp_jensen(pred_log: np.ndarray, resid: np.ndarray) -> np.ndarray:
        adj = float(np.clip(np.var(resid, ddof=1), 0.0, 0.25))
        return np.exp(pred_log + 0.5 * adj)

    for fold in folds_20d:
        tr, te = fold.train_idx, fold.test_idx
        pre = wf_mod.InWindowPreprocessor(use_embed_svd=use_embed_svd)
        X_tr_tree, X_tr_lin = pre.fit_transform(
            df.iloc[tr][list(feature_cols)],
            prep_mat[tr] if use_embed_svd else None,
            qa_mat[tr] if use_embed_svd else None,
        )
        X_te_tree, X_te_lin = pre.transform(
            df.iloc[te][list(feature_cols)],
            prep_mat[te] if use_embed_svd else None,
            qa_mat[te] if use_embed_svd else None,
        )

        # ---- 任務 A：20d 超額報酬 ----
        y_ret_raw = df.iloc[tr]["label_excess_ret_20d"].to_numpy(dtype=np.float64)
        lo, hi = np.quantile(y_ret_raw, [MODEL_CFG.winsor_lower_q, MODEL_CFG.winsor_upper_q])
        y_ret = np.clip(y_ret_raw, lo, hi)

        m_r = Ridge(alpha=MODEL_CFG.ridge_ret_alpha, random_state=MODEL_CFG.random_seed)
        m_r.fit(X_tr_lin, y_ret)
        p_r = m_r.predict(X_te_lin)

        m_rcv, best_ra = exp5_mod.fit_select_ridge_ts(X_tr_lin, y_ret, MODEL_5D_CFG.ridge_ret_alpha_grid)
        p_rcv = m_rcv.predict(X_te_lin)
        ret_alphas.append(best_ra)

        m_lgb = lgb.LGBMRegressor(**MODEL_CFG.lgb_ret_params)
        m_lgb.fit(X_tr_tree, y_ret)
        p_lgb = m_lgb.predict(X_te_tree)

        m_xgb = xgb.XGBRegressor(**MODEL_CFG.xgb_ret_params)
        m_xgb.fit(X_tr_tree, y_ret)
        p_xgb = m_xgb.predict(X_te_tree)

        ret_preds["ridge"][te] = p_r
        ret_preds["ridge_cv"][te] = p_rcv
        ret_preds["lgb"][te] = p_lgb
        ret_preds["xgb"][te] = p_xgb
        ret_preds["ens"][te] = 0.40 * p_lgb + 0.40 * p_xgb + 0.20 * p_r

        # ---- 任務 B：20d 事後已實現波動率 ----
        y_vol = df.iloc[tr]["label_log_rv_20d"].to_numpy(dtype=np.float64)

        mv_r = Ridge(alpha=MODEL_CFG.ridge_vol_alpha, random_state=MODEL_CFG.random_seed)
        mv_r.fit(X_tr_lin, y_vol)
        pv_r = _exp_jensen(mv_r.predict(X_te_lin), y_vol - mv_r.predict(X_tr_lin))

        mv_rcv, best_va = exp5_mod.fit_select_ridge_ts(X_tr_lin, y_vol, MODEL_5D_CFG.ridge_vol_alpha_grid)
        pv_rcv = _exp_jensen(mv_rcv.predict(X_te_lin), y_vol - mv_rcv.predict(X_tr_lin))
        vol_alphas.append(best_va)

        mv_lgb = lgb.LGBMRegressor(**MODEL_CFG.lgb_vol_params)
        mv_lgb.fit(X_tr_tree, y_vol)
        pv_lgb = _exp_jensen(mv_lgb.predict(X_te_tree), y_vol - mv_lgb.predict(X_tr_tree))

        mv_xgb = xgb.XGBRegressor(**MODEL_5D_CFG.xgb_vol_5d_params)
        mv_xgb.fit(X_tr_tree, y_vol)
        pv_xgb = _exp_jensen(mv_xgb.predict(X_te_tree), y_vol - mv_xgb.predict(X_tr_tree))

        vol_preds["ridge"][te] = pv_r
        vol_preds["ridge_cv"][te] = pv_rcv
        vol_preds["lgb"][te] = pv_lgb
        vol_preds["xgb"][te] = pv_xgb
        vol_preds["ens_orig"][te] = 0.50 * pv_lgb + 0.50 * pv_r
        vol_preds["ens_vol"][te] = 0.35 * pv_rcv + 0.35 * pv_lgb + 0.30 * pv_xgb

    diag = {
        "n_total_features": int(len(feature_cols) + (2 * MODEL_CFG.embed_svd_components_per_section if use_embed_svd else 0)),
        "ret_cv_alphas": ret_alphas,
        "vol_cv_alphas": vol_alphas,
    }
    return ret_preds, vol_preds, diag


def plot_fig_rep1_20d_upgrade(m: Dict[str, Any], out_path: Path) -> None:
    """圖 1：20d 模型納入短週期波動特徵前後之雙任務對比（波動率 QLIKE/AUC 與報酬 RankIC/ICIR）。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    pairs = [
        ("Quant\n(M0->V0)", "M0_quant_base", "V0_quant_20d_sv"),
        ("+LLM\n(M1->V1)", "M1_plus_llm", "V1_plus_llm_20d_sv"),
        ("+Embed\n(M2->V2)", "M2_plus_embed", "V2_plus_embed_20d_sv"),
        ("Full\n(M3->V3)", "M3_full_multimodal", "V3_full_20d_sv"),
    ]
    x = np.arange(len(pairs))
    w = 0.27

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=180)
    fig.patch.set_facecolor("white")

    # (a) 20d Volatility QLIKE (Lower is Better)
    ax = axes[0]
    ql_old = [m["orig_20d"][ok]["vol_ridge"]["qlike"] for _, ok, _ in pairs]
    ql_new_r = [m["sv_20d"][nk]["vol_models"]["ridge_cv"]["qlike"] for _, _, nk in pairs]
    ql_new_e = [m["sv_20d"][nk]["vol_models"]["ens_vol"]["qlike"] for _, _, nk in pairs]
    ax.bar(x - w, ql_old, width=w, color="#8C9BA5", label="Original 20d (Ridge)")
    ax.bar(x, ql_new_r, width=w, color="#2E86AB", label="+ShortVol 20d (Ridge TS-CV)")
    ax.bar(x + w, ql_new_e, width=w, color="#C0392B", label="+ShortVol 20d (Ens Vol)")
    for i in range(len(pairs)):
        ax.text(x[i] - w, ql_old[i] + 0.004, f"{ql_old[i]:.3f}", ha="center", fontsize=7.2, color="#555555")
        ax.text(x[i], ql_new_r[i] + 0.004, f"{ql_new_r[i]:.3f}", ha="center", fontsize=7.2, color="#1B365D", fontweight="bold")
        ax.text(x[i] + w, ql_new_e[i] + 0.004, f"{ql_new_e[i]:.3f}", ha="center", fontsize=7.2, color="#922B21", fontweight="bold")
    ax.set_ylim(0.32, 0.455)
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pairs], fontsize=8.3)
    ax.set_ylabel("20d Volatility QLIKE Loss (Lower = Better)", fontsize=8.5)
    ax.set_title("(a) 20d Volatility QLIKE (OOS 2019-2025)", fontsize=10.0, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # (b) 20d Volatility ROC-AUC (Full OOS & 2025 Post-Cutoff)
    ax = axes[1]
    auc_old = [m["orig_20d"][ok]["vol_ridge"]["high_vol_roc_auc"] for _, ok, _ in pairs]
    auc_new = [m["sv_20d"][nk]["vol_models"]["ridge_cv"]["high_vol_roc_auc"] for _, _, nk in pairs]
    auc_25_old = [m["post_2025_orig_20d"][ok]["vol_ridge"]["high_vol_roc_auc"] for _, ok, _ in pairs]
    auc_25_new = [m["post_2025_sv_20d"][nk]["vol_models"]["ridge_cv"]["high_vol_roc_auc"] for _, _, nk in pairs]
    ax.plot(x, auc_old, "o--", color="#7F8C8D", lw=1.8, label="OOS 19-25: Original 20d")
    ax.plot(x, auc_new, "s-", color="#C0392B", lw=2.3, label="OOS 19-25: +ShortVol 20d")
    ax.plot(x, auc_25_old, "^--", color="#5DADE2", lw=1.8, label="2025 Post-Cutoff: Original")
    ax.plot(x, auc_25_new, "D-", color="#1B4F72", lw=2.3, label="2025 Post-Cutoff: +ShortVol")
    for i in range(len(pairs)):
        ax.annotate(f"{auc_new[i]:.4f}", (x[i], auc_new[i]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.3, color="#922B21", fontweight="bold")
        ax.annotate(f"{auc_25_new[i]:.4f}", (x[i], auc_25_new[i]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.3, color="#1B4F72", fontweight="bold")
    ax.set_ylim(0.748, 0.858)
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pairs], fontsize=8.3)
    ax.set_ylabel("Top-20% High-Vol ROC-AUC", fontsize=8.5)
    ax.set_title("(b) 20d High-Vol Warning ROC-AUC Upgrade", fontsize=10.0, fontweight="bold")
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.14), frameon=True, framealpha=0.94, fontsize=7.2)
    ax.grid(alpha=0.25)

    # (c) 20d Excess Return ICIR Comparison (Original vs +ShortVol)
    ax = axes[2]
    icir_old = [m["orig_20d"][ok]["ret_ridge"]["icir"] for _, ok, _ in pairs]
    icir_new = [m["sv_20d"][nk]["ret_models"]["ridge"]["icir"] for _, _, nk in pairs]
    icir_new_cv = [m["sv_20d"][nk]["ret_models"]["ridge_cv"]["icir"] for _, _, nk in pairs]
    ax.bar(x - w, icir_old, width=w, color="#8C9BA5", label="Original 20d (Ridge 150)")
    ax.bar(x, icir_new, width=w, color="#2E86AB", label="+ShortVol 20d (Ridge 150)")
    ax.bar(x + w, icir_new_cv, width=w, color="#2A9D8F", label="+ShortVol 20d (Ridge TS-CV)")
    for i in range(len(pairs)):
        ax.text(x[i] - w, icir_old[i] + 0.010, f"{icir_old[i]:+.2f}", ha="center", fontsize=7.3, color="#555555")
        ax.text(x[i], icir_new[i] + 0.010, f"{icir_new[i]:+.2f}", ha="center", fontsize=7.3, color="#1B365D", fontweight="bold")
        ax.text(x[i] + w, icir_new_cv[i] + 0.010, f"{icir_new_cv[i]:+.2f}", ha="center", fontsize=7.3, color="#1D6F63")
    ax.set_ylim(0.0, 0.56)
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pairs], fontsize=8.3)
    ax.set_ylabel("Quarterly Excess Return ICIR", fontsize=8.5)
    ax.set_title("(c) 20d Excess Return ICIR (OOS 2019-2025)", fontsize=10.0, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(pad=1.3)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fig_rep2_5d_vs_20d_return(
    oos_orig: pd.DataFrame,
    oos_5d: pd.DataFrame,
    oos_20d_sv: pd.DataFrame,
    out_path: Path,
) -> None:
    """圖 2：5 日 vs. 20 日超額報酬深度比較（十分位實際報酬單調性 + 26 季 RankIC 時序）。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8), dpi=180)
    fig.patch.set_facecolor("white")

    # (a) Cross-Sectional Decile Comparison: 5d Best (S1 Ridge TS-CV) vs 20d Best (M3 Ridge & V3 Ridge)
    d5 = ev5_mod.compute_decile_summary(oos_5d, "p5ret_S1_plus_llm_5d_ridge_cv", "label_excess_ret_5d", 10)
    d20_m3 = ev5_mod.compute_decile_summary(oos_orig, "pred_ret20_M3_full_multimodal_ridge", "label_excess_ret_20d", 10)
    d20_v3 = ev5_mod.compute_decile_summary(oos_20d_sv, "p20ret_V3_full_20d_sv_ridge", "label_excess_ret_20d", 10)

    ax = axes[0]
    keys = [f"D{i}" for i in range(1, 11)]
    x = np.arange(10)
    w = 0.27
    ax.bar(x - w, [d5[k]["real_pct"] for k in keys], width=w, color="#2E86AB", label="5d: S1 (+LLM, Ridge TS-CV)")
    ax.bar(x, [d20_m3[k]["real_pct"] for k in keys], width=w, color="#1B365D", label="20d: M3 (Full Multimodal)")
    ax.bar(x + w, [d20_v3[k]["real_pct"] for k in keys], width=w, color="#D1495B", alpha=0.88, label="20d: V3 (Full + ShortVol)")
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(keys, fontsize=8.5)
    ax.set_ylabel("Realized Mean Excess Return (%)", fontsize=9)
    ax.set_title("(a) Cross-Sectional Decile Realized Return: 5d vs. 20d", fontsize=10.3, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)
    ax.grid(axis="y", alpha=0.25)

    # (b) 26-Quarter RankIC Time Series: 5d S1 vs 20d M3
    ax = axes[1]
    q_labels: List[str] = []
    ic_5d_q: List[float] = []
    ic_20d_q: List[float] = []
    is_2025: List[bool] = []
    m5 = oos_5d[["event_id", "cal_year", "cal_quarter", "p5ret_S1_plus_llm_5d_ridge_cv", "label_excess_ret_5d"]].merge(
        oos_orig[["event_id", "pred_ret20_M3_full_multimodal_ridge", "label_excess_ret_20d"]],
        on="event_id",
        how="inner",
    )
    for (yr, q), grp in m5.groupby(["cal_year", "cal_quarter"]):
        if len(grp) < 15:
            continue
        q_labels.append(f"{int(yr)}Q{int(q)}")
        ic_5d_q.append(float(grp["p5ret_S1_plus_llm_5d_ridge_cv"].rank().corr(grp["label_excess_ret_5d"].rank())))
        ic_20d_q.append(float(grp["pred_ret20_M3_full_multimodal_ridge"].rank().corr(grp["label_excess_ret_20d"].rank())))
        is_2025.append(int(yr) >= 2025)

    xq = np.arange(len(q_labels))
    for i, flag in enumerate(is_2025):
        if flag:
            ax.axvspan(i - 0.5, i + 0.5, color="#FDEBD0", alpha=0.7, zorder=0)
    ax.plot(xq, ic_5d_q, "o--", color="#2E86AB", lw=1.6, ms=4.5, label=f"5d S1 Ridge TS-CV (Mean={np.mean(ic_5d_q):+.4f})")
    ax.plot(xq, ic_20d_q, "s-", color="#1B365D", lw=2.1, ms=4.8, label=f"20d M3 Ridge (Mean={np.mean(ic_20d_q):+.4f})")
    ax.axhline(0.0, color="#555555", lw=0.8, ls=":")
    ax.text(xq[-2] + 0.5, 0.36, "2025\nPost-Cutoff", ha="center", fontsize=7.6, color="#A04000", fontweight="bold")
    ax.set_xticks(xq[::2])
    ax.set_xticklabels([q_labels[i] for i in range(0, len(q_labels), 2)], rotation=40, ha="right", fontsize=7.6)
    ax.set_ylabel("Quarterly Cross-Sectional RankIC", fontsize=9)
    ax.set_title("(b) 26-Quarter OOS RankIC Trajectory: 5d vs. 20d", fontsize=10.3, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.0)
    ax.grid(alpha=0.25)

    plt.tight_layout(pad=1.4)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fig_rep3_5d_vs_20d_vol(
    oos_5d: pd.DataFrame,
    oos_20d_sv: pd.DataFrame,
    metrics_20d: Dict[str, Any],
    out_path: Path,
) -> None:
    """圖 3：5 日 vs. 20 日波動率預測視覺化（十分位校準曲線、ROC 曲線與極端爆表捕捉對照）。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), dpi=180)
    fig.patch.set_facecolor("white")

    # (a) Decile Calibration: Predicted vs Realized Annualized RV (5d S3 Ens & 20d V3 Ens)
    ax = axes[0]
    for df_sub, pcol, rcol, label, col, mk in (
        (oos_5d, "p5vol_S3_full_5d_ens_vol", "label_rv_5d", "5d S3 Ens", "#2E86AB", "o"),
        (oos_20d_sv, "p20vol_V3_full_20d_sv_ens_vol", "label_rv_20d", "20d V3 Ens", "#C0392B", "s"),
    ):
        tmp = df_sub[[pcol, rcol]].dropna().copy()
        tmp["dec"] = pd.qcut(tmp[pcol].rank(method="first"), 10, labels=range(1, 11))
        g = tmp.groupby("dec", observed=False).mean() * 100.0
        decs = np.arange(1, 11)
        ax.plot(decs, g[rcol], f"{mk}-", color=col, lw=2.1, label=f"{label} Realized")
        ax.plot(decs, g[pcol], f"{mk}--", color=col, lw=1.4, alpha=0.65, label=f"{label} Predicted")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Predicted Volatility Decile (1=Calm, 10=Extreme)", fontsize=8.4)
    ax.set_ylabel("Annualized Realized Volatility (%)", fontsize=8.6)
    ax.set_title("(a) Volatility Decile Calibration: 5d vs. 20d", fontsize=10.0, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)
    ax.grid(alpha=0.25)

    # (b) High-Volatility Top-20% Warning ROC Curves
    ax = axes[1]
    for df_sub, pcol, rcol, name, col, ls in (
        (oos_5d, "p5vol_S0_quant_5d_ridge_cv", "label_rv_5d", "5d S0 Ridge TS-CV", "#5DADE2", "--"),
        (oos_5d, "p5vol_S3_full_5d_ens_vol", "label_rv_5d", "5d S3 Full Ens", "#2E86AB", "-"),
        (oos_20d_sv, "p20vol_V0_quant_20d_sv_ridge_cv", "label_rv_20d", "20d V0 Ridge TS-CV", "#E59866", "--"),
        (oos_20d_sv, "p20vol_V3_full_20d_sv_ridge_cv", "label_rv_20d", "20d V3 Ridge TS-CV", "#C0392B", "-"),
    ):
        yt = df_sub[rcol].to_numpy(dtype=float)
        yp = df_sub[pcol].to_numpy(dtype=float)
        ybin = (yt >= np.quantile(yt, 0.80)).astype(int)
        fpr, tpr, _ = roc_curve(ybin, yp)
        auc = bt_mod.evaluate_volatility_predictions(df_sub, pcol, rcol)["high_vol_roc_auc"]
        ax.plot(fpr, tpr, color=col, ls=ls, lw=1.9, label=f"{name} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#AAAAAA", ls=":", lw=1.0)
    ax.set_xlabel("False Positive Rate", fontsize=8.6)
    ax.set_ylabel("True Positive Rate", fontsize=8.6)
    ax.set_title("(b) Top-20% High-Vol Early Warning ROC", fontsize=10.0, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.3)
    ax.grid(alpha=0.25)

    # (c) Extreme Shock (>=60% Realized RV) Capture Rate & Mean Alert Level
    ax = axes[2]
    c5_old = ev5_mod.compute_extreme_vol_capture(
        pq.read_table(OOS_PREDICTIONS_PATH).to_pandas(), "pred_rv5_M3_full_multimodal_ens", "label_rv_5d"
    )
    c5_new = ev5_mod.compute_extreme_vol_capture(oos_5d, "p5vol_S3_full_5d_ens_vol", "label_rv_5d")
    c20_old = ev5_mod.compute_extreme_vol_capture(
        pq.read_table(OOS_PREDICTIONS_PATH).to_pandas(), "pred_rv20_M3_full_multimodal_ridge", "label_rv_20d"
    )
    c20_new = metrics_20d["sv_20d"]["V3_full_20d_sv"]["extreme_vol_60pct"]

    cats = ["5d Before\n(M3)", "5d After\n(S3)", "20d Before\n(M3)", "20d After\n(V3)"]
    caps = [
        c5_old["pct_flagged_top20"] * 100.0,
        c5_new["pct_flagged_top20"] * 100.0,
        c20_old["pct_flagged_top20"] * 100.0,
        c20_new["pct_flagged_top20"] * 100.0,
    ]
    alerts = [
        c5_old["mean_predicted_rv"] * 100.0,
        c5_new["mean_predicted_rv"] * 100.0,
        c20_old["mean_predicted_rv"] * 100.0,
        c20_new["mean_predicted_rv"] * 100.0,
    ]
    colors = ["#95A5A6", "#2E86AB", "#95A5A6", "#C0392B"]
    xb = np.arange(4)
    bars = ax.bar(xb, caps, width=0.55, color=colors)
    for i, bar in enumerate(bars):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            caps[i] + 1.4,
            f"{caps[i]:.1f}%\n(Alert {alerts[i]:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold" if i in (1, 3) else "normal",
        )
    ax.set_ylim(0, 102)
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylabel("Extreme Shock (RV >= 60%) Flagged in Top-20% (%)", fontsize=8.2)
    ax.set_title("(c) Extreme Volatility Shock Capture Upgrade", fontsize=10.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(pad=1.3)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_20d_shortvol_experiment() -> Dict[str, Any]:
    """執行 20d 納入短週期波動特徵實驗並產出全部報告視覺化圖表。"""
    ensure_project_dirs()
    df = pq.read_table(MODEL_DATASET_PATH).to_pandas()
    df = df.sort_values(["event_trading_date", "symbol", "event_id"]).reset_index(drop=True)
    prep_mat, qa_mat = wf_mod.load_aligned_embedding_matrices(df["event_id"].astype(str).tolist())

    folds_20d = wf_mod.generate_walkforward_folds(df, horizon_days=20)
    print(f"[20d+SV] 啟動 20 日納入短週期波動特徵對照實驗（4 組消融 V0–V3，折數={len(folds_20d)}）...")

    out_cols: Dict[str, Any] = {}
    diags: Dict[str, Any] = {}
    for abl_name in ABLATION_SETS_20D_SV:
        use_svd = abl_name in ("V2_plus_embed_20d_sv", "V3_full_20d_sv")
        fcols = resolve_20d_sv_features(abl_name, exclude_close_only=False)
        print(f"  -> 訓練 {abl_name}（基礎特徵={len(fcols)}, 視窗內 SVD={use_svd}）...")
        ret_p, vol_p, diag = run_20d_sv_walkforward(df, folds_20d, fcols, use_svd, prep_mat, qa_mat)
        for mname, arr in ret_p.items():
            out_cols[f"p20ret_{abl_name}_{mname}"] = arr
        for mname, arr in vol_p.items():
            out_cols[f"p20vol_{abl_name}_{mname}"] = arr
        diags[abl_name] = diag

    keep_cols = [*KEY_META_COLUMNS, "pre_vix_close", "pre_rv_5d", "pre_rv_20d", "pre_hl_range_5d", *LABEL_COLUMNS]
    oos_20d_sv = pd.concat([df[keep_cols], pd.DataFrame(out_cols, index=df.index)], axis=1)
    ev_dt = pd.to_datetime(oos_20d_sv["event_trading_date"])
    oos_20d_sv["cal_year"] = ev_dt.dt.year
    oos_20d_sv["cal_quarter"] = ev_dt.dt.quarter
    oos_20d_sv = oos_20d_sv[oos_20d_sv["cal_year"].isin(MODEL_CFG.oos_test_years)].reset_index(drop=True)

    pred_cols = list(out_cols.keys())
    assert not oos_20d_sv[pred_cols].isna().any().any(), "20d+SV 預測表存在 NaN！"
    assert np.isfinite(oos_20d_sv[pred_cols].to_numpy(dtype=float)).all(), "20d+SV 預測表存在 Inf！"
    atomic_write_parquet(oos_20d_sv, OOS_PREDICTIONS_20D_SV_PATH)

    # 讀取原 20d 與 5d 預測表進行完全對齊評估
    oos_orig = pq.read_table(OOS_PREDICTIONS_PATH).to_pandas()
    oos_5d = pq.read_table(OOS_PREDICTIONS_5D_PATH).to_pandas()

    p25_orig = oos_orig[oos_orig["cal_year"] >= QUANT_CFG.post_cutoff_start_year]
    p25_sv = oos_20d_sv[oos_20d_sv["cal_year"] >= QUANT_CFG.post_cutoff_start_year]

    orig_20d: Dict[str, Any] = {}
    post_2025_orig_20d: Dict[str, Any] = {}
    for abl in ABLATION_SETS:
        orig_20d[abl] = {
            "ret_ridge": bt_mod.compute_quarterly_rank_ic(oos_orig, f"pred_ret20_{abl}_ridge", "label_excess_ret_20d"),
            "vol_ridge": bt_mod.evaluate_volatility_predictions(oos_orig, f"pred_rv20_{abl}_ridge", "label_rv_20d"),
            "vol_ens": bt_mod.evaluate_volatility_predictions(oos_orig, f"pred_rv20_{abl}_ens", "label_rv_20d"),
            "extreme_vol_60pct": ev5_mod.compute_extreme_vol_capture(oos_orig, f"pred_rv20_{abl}_ridge", "label_rv_20d"),
            "quintiles_ridge": ev5_mod.compute_decile_summary(oos_orig, f"pred_ret20_{abl}_ridge", "label_excess_ret_20d", 5),
        }
        post_2025_orig_20d[abl] = {
            "ret_ridge": bt_mod.compute_quarterly_rank_ic(p25_orig, f"pred_ret20_{abl}_ridge", "label_excess_ret_20d"),
            "vol_ridge": bt_mod.evaluate_volatility_predictions(p25_orig, f"pred_rv20_{abl}_ridge", "label_rv_20d"),
            "vol_ens": bt_mod.evaluate_volatility_predictions(p25_orig, f"pred_rv20_{abl}_ens", "label_rv_20d"),
        }

    sv_20d: Dict[str, Any] = {}
    post_2025_sv_20d: Dict[str, Any] = {}
    for abl in ABLATION_SETS_20D_SV:
        sv_20d[abl] = {
            "diag": diags[abl],
            "ret_models": {
                m: bt_mod.compute_quarterly_rank_ic(oos_20d_sv, f"p20ret_{abl}_{m}", "label_excess_ret_20d")
                for m in ("ridge", "ridge_cv", "lgb", "xgb", "ens")
            },
            "vol_models": {
                m: bt_mod.evaluate_volatility_predictions(oos_20d_sv, f"p20vol_{abl}_{m}", "label_rv_20d")
                for m in ("ridge", "ridge_cv", "lgb", "xgb", "ens_orig", "ens_vol")
            },
            "extreme_vol_60pct": ev5_mod.compute_extreme_vol_capture(oos_20d_sv, f"p20vol_{abl}_ens_vol", "label_rv_20d"),
            "extreme_vol_60pct_ridge_cv": ev5_mod.compute_extreme_vol_capture(oos_20d_sv, f"p20vol_{abl}_ridge_cv", "label_rv_20d"),
            "quintiles_ridge": ev5_mod.compute_decile_summary(oos_20d_sv, f"p20ret_{abl}_ridge", "label_excess_ret_20d", 5),
        }
        post_2025_sv_20d[abl] = {
            "ret_models": {
                m: bt_mod.compute_quarterly_rank_ic(p25_sv, f"p20ret_{abl}_{m}", "label_excess_ret_20d")
                for m in ("ridge", "ridge_cv", "lgb", "xgb", "ens")
            },
            "vol_models": {
                m: bt_mod.evaluate_volatility_predictions(p25_sv, f"p20vol_{abl}_{m}", "label_rv_20d")
                for m in ("ridge", "ridge_cv", "lgb", "xgb", "ens_orig", "ens_vol")
            },
        }

    metrics: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "oos_n_events": int(len(oos_20d_sv)),
        "post_cutoff_2025_n_events": int(len(p25_sv)),
        "orig_20d": orig_20d,
        "sv_20d": sv_20d,
        "post_2025_orig_20d": post_2025_orig_20d,
        "post_2025_sv_20d": post_2025_sv_20d,
    }

    STAGE5_20D_SV_METRICS_JSON.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_20d_sv_report(metrics, STAGE5_20D_SV_REPORT_MD)

    fig1 = STAGE5_FIGURES_DIR / "fig_rep1_20d_shortvol_upgrade.png"
    fig2 = STAGE5_FIGURES_DIR / "fig_rep2_5d_vs_20d_return_compare.png"
    fig3 = STAGE5_FIGURES_DIR / "fig_rep3_5d_vs_20d_vol_compare.png"
    plot_fig_rep1_20d_upgrade(metrics, fig1)
    plot_fig_rep2_5d_vs_20d_return(oos_orig, oos_5d, oos_20d_sv, fig2)
    plot_fig_rep3_5d_vs_20d_vol(oos_5d, oos_20d_sv, metrics, fig3)

    print(f"[20d+SV] 指標 JSON：{STAGE5_20D_SV_METRICS_JSON}")
    print(f"[20d+SV] 報告 MD：{STAGE5_20D_SV_REPORT_MD}")
    print(f"[20d+SV] 報告視覺化圖表已產出：{fig1.name}, {fig2.name}, {fig3.name}")
    return metrics


def write_20d_sv_report(m: Dict[str, Any], md_path: Path) -> None:
    """輸出 20d 納入短週期波動特徵前後對照報告（Markdown）。"""
    pairs = [
        ("Quant (`M0 -> V0`)", "M0_quant_base", "V0_quant_20d_sv"),
        ("+LLM (`M1 -> V1`)", "M1_plus_llm", "V1_plus_llm_20d_sv"),
        ("+Embed (`M2 -> V2`)", "M2_plus_embed", "V2_plus_embed_20d_sv"),
        ("Full (`M3 -> V3`)", "M3_full_multimodal", "V3_full_20d_sv"),
    ]
    lines: List[str] = [
        "# 20 日預測模型納入短週期波動特徵前後對照報告",
        "",
        f"- **產出時間 (UTC)**：`{m['generated_at_utc']}`",
        f"- **嚴格 OOS 樣本**：`2019–2025` 共 `{m['oos_n_events']:,}` 場（2025 Post-Cutoff `{m['post_cutoff_2025_n_events']}` 場），硬性 20d Purge Gap。",
        "",
        "## 一、任務 B（20 日波動率）：納入短週期波動特徵前後對照",
        "",
        "| 消融組別 | 原 20d Ridge QLIKE / IC / AUC | +ShortVol `Ridge TS-CV` QLIKE / IC / AUC | +ShortVol `Ens Vol` QLIKE / IC / AUC | 原 2025 QLIKE / AUC | +ShortVol 2025 `Ridge TS-CV` QLIKE / AUC | 極端波動(>=60%)捕捉變化 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, ok, nk in pairs:
        vo = m["orig_20d"][ok]["vol_ridge"]
        vn_r = m["sv_20d"][nk]["vol_models"]["ridge_cv"]
        vn_e = m["sv_20d"][nk]["vol_models"]["ens_vol"]
        p25_o = m["post_2025_orig_20d"][ok]["vol_ridge"]
        p25_n = m["post_2025_sv_20d"][nk]["vol_models"]["ridge_cv"]
        ext_o = m["orig_20d"][ok]["extreme_vol_60pct"]["pct_flagged_top20"] * 100.0
        ext_n = m["sv_20d"][nk]["extreme_vol_60pct"]["pct_flagged_top20"] * 100.0
        lines.append(
            f"| {label} | {vo['qlike']:.4f} / {vo['rank_ic']:+.4f} / {vo['high_vol_roc_auc']:.4f} | "
            f"**{vn_r['qlike']:.4f}** / **{vn_r['rank_ic']:+.4f}** / **{vn_r['high_vol_roc_auc']:.4f}** | "
            f"**{vn_e['qlike']:.4f}** / {vn_e['rank_ic']:+.4f} / **{vn_e['high_vol_roc_auc']:.4f}** | "
            f"{p25_o['qlike']:.4f} / {p25_o['high_vol_roc_auc']:.4f} | "
            f"**{p25_n['qlike']:.4f}** / **{p25_n['high_vol_roc_auc']:.4f}** | "
            f"{ext_o:.1f}% -> **{ext_n:.1f}%** |"
        )

    lines.extend(
        [
            "",
            "## 二、任務 A（20 日超額報酬）：納入短週期波動特徵前後對照",
            "",
            "| 消融組別 | 原 20d Ridge IC / ICIR / Q5 | +ShortVol `Ridge(150)` IC / ICIR / Q5 | +ShortVol `Ridge TS-CV` IC / ICIR | 原 2025 IC | +ShortVol 2025 `Ridge(150)` IC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for label, ok, nk in pairs:
        ro = m["orig_20d"][ok]["ret_ridge"]
        qo = m["orig_20d"][ok]["quintiles_ridge"]["Q5"]["real_pct"]
        rn = m["sv_20d"][nk]["ret_models"]["ridge"]
        qn = m["sv_20d"][nk]["quintiles_ridge"]["Q5"]["real_pct"]
        rncv = m["sv_20d"][nk]["ret_models"]["ridge_cv"]
        p25_o = m["post_2025_orig_20d"][ok]["ret_ridge"]["mean_ic"]
        p25_n = m["post_2025_sv_20d"][nk]["ret_models"]["ridge"]["mean_ic"]
        lines.append(
            f"| {label} | {ro['mean_ic']:+.4f} / {ro['icir']:+.3f} / {qo:+.2f}% | "
            f"**{rn['mean_ic']:+.4f}** / **{rn['icir']:+.3f}** / **{qn:+.2f}%** | "
            f"{rncv['mean_ic']:+.4f} / {rncv['icir']:+.3f} | "
            f"{p25_o:+.4f} | **{p25_n:+.4f}** |"
        )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run_20d_shortvol_experiment()
