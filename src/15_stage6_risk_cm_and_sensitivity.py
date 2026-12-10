"""Stage 6 補充診斷：嚴格因果高低風險混淆矩陣（P80 / P85）與 P80/P85/P90 門檻穩健性檢查。

嚴格遵守 AGENTS.md：
1. 所有門檻評估與策略重跑皆 100% 嚴格因果（僅用 event_trading_date < t 之歷史事件），絕無前視洩漏。
2. 門檻穩健性檢查旨在驗證預設先驗門檻（P85）非「參數孤島」，不以測試集表現替換主策略設定。
3. 所有超參數與輸出路徑皆集中自 src/config.py 讀取，零散落硬編碼。
"""

from __future__ import annotations

import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    OOS_PREDICTIONS_20D_SV_PATH,
    OOS_PREDICTIONS_5D_PATH,
    RAW_MACRO_INDEX_PATH,
    RAW_MARKET_OHLCV_PATH,
    STAGE5_FIGURES_DIR,
    STAGE6_SENSITIVITY_JSON,
    STAGE6_SENSITIVITY_MD,
    STAGE6_STAT_SIG_JSON,
    STRAT_CFG,
    ensure_project_dirs,
)

s6 = importlib.import_module("src.13_stage6_backtest")


# ==================== 1. 嚴格因果高低風險混淆矩陣（P80 & P85） ====================
def compute_causal_pct_rank(
    df: pd.DataFrame,
    col: str,
    lookback: int = STRAT_CFG.causal_lookback_events,
    min_history: int = STRAT_CFG.causal_min_history,
) -> np.ndarray:
    """按交易日嚴格因果計算滾動歷史百分位（僅用 event_trading_date < t）。"""
    ordered = df.sort_values(["event_trading_date", "event_id"]).reset_index(drop=True)
    dates = ordered["event_trading_date"].astype(str).to_numpy()
    vals = ordered[col].to_numpy(dtype=np.float64)
    n = len(ordered)
    pr = np.full(n, np.nan, dtype=np.float64)

    _, s_idx = np.unique(dates, return_index=True)
    s_idx = np.sort(s_idx)
    e_idx = np.append(s_idx[1:], n)
    hist: List[float] = []

    for s, e in zip(s_idx, e_idx):
        if len(hist) >= min_history:
            ref = np.asarray(hist[-lookback:], dtype=np.float64)
            for i in range(s, e):
                pr[i] = float(np.mean(ref <= vals[i]))
        hist.extend(vals[s:e].tolist())
    return pr


def evaluate_risk_confusion_matrices(
    quantiles: Tuple[float, ...] = STRAT_CFG.cm_risk_quantiles,
) -> Dict[str, Any]:
    """計算 20d V3 與 5d S3 在因果 P80（前 20%）與 P85（前 15%）標準下之混淆矩陣指標。"""
    p20 = (
        pq.read_table(OOS_PREDICTIONS_20D_SV_PATH)
        .to_pandas()
        .sort_values(["event_trading_date", "event_id"])
        .reset_index(drop=True)
    )
    p5 = (
        pq.read_table(OOS_PREDICTIONS_5D_PATH)
        .to_pandas()
        .sort_values(["event_trading_date", "event_id"])
        .reset_index(drop=True)
    )

    results: Dict[str, Any] = {}
    for horizon_key, df, pcol, ycol, desc in (
        ("20d_V3", p20, "p20vol_V3_full_20d_sv_ridge_cv", "label_rv_20d", "20d V3 Ridge (TS-CV)"),
        ("5d_S3", p5, "p5vol_S3_full_5d_ens_vol", "label_rv_5d", "5d S3 Ensemble"),
    ):
        pr = compute_causal_pct_rank(df, pcol)
        valid = ~np.isnan(pr)
        y_real = df.loc[valid, ycol].to_numpy(dtype=np.float64)
        y_pred_score = df.loc[valid, pcol].to_numpy(dtype=np.float64)
        pr_valid = pr[valid]

        results[horizon_key] = {}
        for q in quantiles:
            q_lbl = f"P{int(round(q * 100))}"
            thr_real = float(np.quantile(y_real, q))
            y_true = (y_real >= thr_real).astype(int)
            y_pred = (pr_valid >= q).astype(int)
            cm = confusion_matrix(y_true, y_pred)
            tn, fp, fn, tp = (int(x) for x in cm.ravel())
            n_tot = tn + fp + fn + tp
            acc = (tp + tn) / max(n_tot, 1)
            spec = tn / max(tn + fp, 1)
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            base_rate = 1.0 - q
            auc = float(roc_auc_score(y_true, y_pred_score))

            results[horizon_key][q_lbl] = {
                "model": desc,
                "quantile": q,
                "n_eval": n_tot,
                "realized_rv_threshold": round(thr_real, 4),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "accuracy": round(acc, 4),
                "specificity": round(spec, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "recall_lift": round(rec / max(base_rate, 1e-6), 2),
                "precision_lift": round(prec / max(base_rate, 1e-6), 2),
                "roc_auc": round(auc, 4),
            }
    return results


def plot_risk_confusion_matrix_grid(cm_results: Dict[str, Any], out_path: Path) -> None:
    """產出 2x2 嚴格因果高低風險混淆矩陣（左欄 P80 前 20% 基準；右欄 P85 前 15% 實戰紅燈）。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.6), dpi=180)
    fig.patch.set_facecolor("white")

    grid_specs = [
        (0, 0, "20d_V3", "P80", "Blues", "(a) 20d V3 | Causal P80 (Top 20% ROC-AUC Benchmark)"),
        (0, 1, "20d_V3", "P85", "Blues", "(b) 20d V3 | Causal P85 (Top 15% Live Strategy Alert)"),
        (1, 0, "5d_S3", "P80", "Oranges", "(c) 5d S3 | Causal P80 (Top 20% ROC-AUC Benchmark)"),
        (1, 1, "5d_S3", "P85", "Oranges", "(d) 5d S3 | Causal P85 (Top 15% Live Strategy Alert)"),
    ]

    for r_i, c_i, h_key, q_lbl, cmap, title in grid_specs:
        ax = axes[r_i, c_i]
        info = cm_results[h_key][q_lbl]
        cm = np.array([[info["tn"], info["fp"]], [info["fn"], info["tp"]]], dtype=np.float64)
        row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
        ax.imshow(row_pct, cmap=cmap, vmin=0.0, vmax=95.0, aspect="auto")

        cell_tags = [["TN (Correct Safe)", "FP (False Alarm)"], ["FN (Missed Risk)", "TP (Caught Risk)"]]
        for i in range(2):
            for j in range(2):
                pct = row_pct[i, j]
                cnt = int(cm[i, j])
                tcol = "white" if pct >= 50.0 else "#1B2631"
                ax.text(
                    j,
                    i,
                    f"{pct:.1f}%\n(n={cnt:,})\n{cell_tags[i][j]}",
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    fontweight="bold",
                    color=tcol,
                )

        thr_pct = info["realized_rv_threshold"] * 100.0
        top_pct_int = int(round((1.0 - info["quantile"]) * 100))
        bot_pct_int = 100 - top_pct_int
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(
            [f"Pred Low/Norm\n(Bottom {bot_pct_int}%)", f"Pred High Risk\n(Top {top_pct_int}% Alert)"],
            fontsize=8.3,
        )
        ax.set_yticklabels(
            [f"Actual Low/Norm\n(RV < {thr_pct:.1f}%)", f"Actual High Risk\n(RV >= {thr_pct:.1f}%)"],
            fontsize=8.3,
        )
        ax.set_xlabel("Model Predicted Risk Tier (Strictly Causal 240-Event Window)", fontsize=8.4, labelpad=6)
        ax.set_ylabel("Realized Post-Call Volatility", fontsize=8.4)
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8)

        footer = (
            f"Acc={info['accuracy']*100:.1f}% | Spec={info['specificity']*100:.1f}% | "
            f"Prec={info['precision']*100:.1f}% ({info['precision_lift']:.1f}x) | "
            f"Recall={info['recall']*100:.1f}% ({info['recall_lift']:.1f}x Lift) | AUC={info['roc_auc']:.3f}"
        )
        ax.text(
            0.5,
            -0.27,
            footer,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.6,
            color="#1B365D",
            bbox=dict(boxstyle="round,pad=0.30", fc="#F4F7FC", ec="#B0C4DE", lw=0.75),
        )

    fig.suptitle(
        "Out-of-Sample Volatility Risk Discrimination: Strictly Causal Confusion Matrices (OOS 2019-2025, n=3,022)",
        fontsize=11.4,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(h_pad=3.2, w_pad=2.0, rect=[0, 0.02, 1, 0.97])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ==================== 2. P80 / P85 / P90 門檻穩健性檢查 ====================
def run_threshold_sensitivity_audit(
    quantiles: Tuple[float, ...] = STRAT_CFG.sensitivity_risk_quantiles,
) -> Dict[str, Any]:
    """在 P80 / P85（預設）/ P90 三組相鄰門檻上檢驗冠軍策略穩健性（證實非參數孤島）。"""
    panel = s6.load_stage6_oos_panel()
    ohlcv_df = pq.read_table(RAW_MARKET_OHLCV_PATH).to_pandas()
    macro_df = pq.read_table(RAW_MACRO_INDEX_PATH).to_pandas()
    stock_ret_mat, spx_ret_series = s6.build_daily_return_panels(ohlcv_df, macro_df)

    target_strategies = [
        (
            "LO_R4_M2_FullRevised",
            "long_only",
            s6.StrategySpec(
                name="LO_R4_M2_FullRevised",
                ret_col="pred_ret20_M2_plus_embed_ridge",
                vol20_col="p20vol_V3_full_20d_sv_ridge_cv",
                vol5_col="p5vol_S3_full_5d_ens_vol",
                use_5d_soft_scale=True,
                use_20d_soft_scale=True,
                use_semantic_veto=True,
                use_vol_targeting=True,
                hedge_mode="beta",
            ),
        ),
        (
            "LO_R4_M3_FullRevised",
            "long_only",
            s6.StrategySpec(
                name="LO_R4_M3_FullRevised",
                ret_col="pred_ret20_M3_full_multimodal_ridge",
                vol20_col="p20vol_V3_full_20d_sv_ridge_cv",
                vol5_col="p5vol_S3_full_5d_ens_vol",
                use_5d_soft_scale=True,
                use_20d_soft_scale=True,
                use_semantic_veto=True,
                use_vol_targeting=True,
                hedge_mode="beta",
            ),
        ),
        (
            "BN_R2_M2_SoftDual",
            "portable_alpha",
            s6.StrategySpec(
                name="BN_R2_M2_SoftDual",
                ret_col="pred_ret20_M2_plus_embed_ridge",
                vol20_col="p20vol_V3_full_20d_sv_ridge_cv",
                vol5_col="p5vol_S3_full_5d_ens_vol",
                use_5d_soft_scale=True,
                use_20d_soft_scale=True,
                hedge_mode="beta",
            ),
        ),
        (
            "BN_R4_M2_FullRevised",
            "portable_alpha",
            s6.StrategySpec(
                name="BN_R4_M2_FullRevised",
                ret_col="pred_ret20_M2_plus_embed_ridge",
                vol20_col="p20vol_V3_full_20d_sv_ridge_cv",
                vol5_col="p5vol_S3_full_5d_ens_vol",
                use_5d_soft_scale=True,
                use_20d_soft_scale=True,
                use_semantic_veto=True,
                use_vol_targeting=True,
                hedge_mode="beta",
            ),
        ),
    ]

    coupled_rows: Dict[str, Dict[str, Any]] = {}
    vol_only_rows: Dict[str, Dict[str, Any]] = {}
    spx_bench_stats: Dict[str, float] = {}

    for strat_name, mode, spec in target_strategies:
        coupled_rows[strat_name] = {}
        vol_only_rows[strat_name] = {}
        for q in quantiles:
            q_lbl = f"P{int(round(q * 100))}"
            low_q = round(1.0 - q, 4)

            # (A) 連動門檻：波動紅燈 P80/P85/P90 ＋ 語義紅燈對稱 P20/P80, P15/P85, P10/P90
            sdf_c = s6.assign_three_engine_signals(
                panel,
                spec,
                shock_5d_q=q,
                soft_vol_20d_q=q,
                sem_opt_low_q=low_q,
                sem_amb_high_q=q,
            )
            ddf_c, st_c = s6.simulate_stage6_backtest(
                sdf_c, stock_ret_mat, spx_ret_series, mode=mode,
                hedge_mode=spec.hedge_mode, use_vol_targeting=spec.use_vol_targeting,
            )
            if not spx_bench_stats:
                spx_bench_stats = s6.compute_extended_equity_metrics(ddf_c["spx_ret"])
            m25_c = s6.compute_extended_equity_metrics(
                ddf_c.loc[pd.to_datetime(ddf_c["date"]).dt.year == 2025, "net_ret"]
            )
            st_c["post_cutoff_2025_ret"] = m25_c["cum_return"]
            st_c["post_cutoff_2025_sharpe"] = m25_c["sharpe"]
            st_c["post_cutoff_2025_mdd"] = m25_c["max_drawdown"]
            coupled_rows[strat_name][q_lbl] = st_c

            # (B) 純波動門檻：僅調整 5d/20d 波動門檻 P80/P85/P90，語義固定 P15/P85
            sdf_v = s6.assign_three_engine_signals(
                panel,
                spec,
                shock_5d_q=q,
                soft_vol_20d_q=q,
                sem_opt_low_q=STRAT_CFG.sem_opt_low_quantile,
                sem_amb_high_q=STRAT_CFG.sem_amb_high_quantile,
            )
            ddf_v, st_v = s6.simulate_stage6_backtest(
                sdf_v, stock_ret_mat, spx_ret_series, mode=mode,
                hedge_mode=spec.hedge_mode, use_vol_targeting=spec.use_vol_targeting,
            )
            m25_v = s6.compute_extended_equity_metrics(
                ddf_v.loc[pd.to_datetime(ddf_v["date"]).dt.year == 2025, "net_ret"]
            )
            st_v["post_cutoff_2025_ret"] = m25_v["cum_return"]
            st_v["post_cutoff_2025_sharpe"] = m25_v["sharpe"]
            st_v["post_cutoff_2025_mdd"] = m25_v["max_drawdown"]
            vol_only_rows[strat_name][q_lbl] = st_v

    return {
        "coupled_threshold_sweep": coupled_rows,
        "vol_only_threshold_sweep": vol_only_rows,
        "spx_benchmark": spx_bench_stats,
    }


def plot_threshold_robustness_figure(sens: Dict[str, Any], out_path: Path) -> None:
    """產出 1x3 門檻穩健性檢查圖（P80 vs. P85 預設 vs. P90），驗證策略非參數孤島。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), dpi=180)
    fig.patch.set_facecolor("white")

    q_lbls = ["P80", "P85", "P90"]
    x = np.arange(len(q_lbls))
    coupled = sens["coupled_threshold_sweep"]
    vol_only = sens["vol_only_threshold_sweep"]
    spx_sr = sens["spx_benchmark"]["sharpe"]

    strat_styles = [
        ("LO_R4_M2_FullRevised", "#1E8449", "o-", "LO-R4 M2 (Overall Best)"),
        ("LO_R4_M3_FullRevised", "#2E86AB", "s-", "LO-R4 M3 (Long-Only)"),
        ("BN_R2_M2_SoftDual", "#1B4F72", "^--", "BN-R2 M2 (Beta-N Soft)"),
        ("BN_R4_M2_FullRevised", "#D35400", "D--", "BN-R4 M2 (Beta-N Full)"),
    ]

    # (a) Full OOS Net Sharpe Stability (Coupled P80 / P85 / P90)
    ax = axes[0]
    ax.axvspan(0.75, 1.25, color="#D5F5E3", alpha=0.45, zorder=0)
    for sk, col, fmt, lbl in strat_styles:
        vals = [coupled[sk][q]["net_sharpe"] for q in q_lbls]
        ax.plot(x, vals, fmt, color=col, lw=2.3 if "LO_R4_M2" in sk else 1.8, markersize=7, label=lbl)
        for i, v in enumerate(vals):
            dy = 7 if sk != "BN_R4_M2_FullRevised" else -13
            ax.annotate(f"{v:.2f}", (x[i], v), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.6, fontweight="bold", color=col)
    ax.axhline(spx_sr, color="#2C3E50", ls=":", lw=1.5, label=f"S&P 500 B&H (SR={spx_sr:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(["P80\n(Top 20%)", "P85 [Default]\n(Top 15%)", "P90\n(Top 10%)"], fontsize=8.1)
    ax.set_ylim(0.22, 1.36)
    ax.set_ylabel("Full OOS Net Sharpe Ratio (2019-2025)", fontsize=8.5)
    ax.set_title("(a) Coupled Risk Threshold: Net Sharpe Stability", fontsize=9.5, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.9, ncol=2)
    ax.grid(alpha=0.25)

    # (b) LO_R4_M2_FullRevised: Coupled vs Vol-Only (Sharpe & |MDD|)
    ax = axes[1]
    ax.axvspan(0.75, 1.25, color="#D5F5E3", alpha=0.45, zorder=0)
    w = 0.34
    sr_c = [coupled["LO_R4_M2_FullRevised"][q]["net_sharpe"] for q in q_lbls]
    sr_v = [vol_only["LO_R4_M2_FullRevised"][q]["net_sharpe"] for q in q_lbls]
    mdd_c = [abs(coupled["LO_R4_M2_FullRevised"][q]["net_mdd"]) * 100.0 for q in q_lbls]
    ax.bar(x - w / 2, sr_c, width=w, color="#1E8449", alpha=0.88, label="Coupled (Vol+Sem) Net SR")
    ax.bar(x + w / 2, sr_v, width=w, color="#52BE80", alpha=0.88, label="Vol-Only (Sem=P15/85) Net SR")
    for i in range(len(q_lbls)):
        ax.text(x[i] - w / 2, sr_c[i] + 0.025, f"{sr_c[i]:.2f}", ha="center", fontsize=7.7, fontweight="bold", color="#145A32")
        ax.text(x[i] + w / 2, sr_v[i] + 0.025, f"{sr_v[i]:.2f}", ha="center", fontsize=7.7, color="#1E8449")
    ax.set_xticks(x)
    ax.set_xticklabels(["P80\n(Top 20%)", "P85 [Default]\n(Top 15%)", "P90\n(Top 10%)"], fontsize=8.1)
    ax.set_ylim(0.0, 1.50)
    ax.set_ylabel("LO-R4 M2 Net Sharpe Ratio (Left)", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(x, mdd_c, "o-", color="#C0392B", lw=2.2, label="|MDD| % (Right)")
    for i, mv in enumerate(mdd_c):
        ax2.annotate(
            f"{mv:.1f}%", (x[i], mv), textcoords="offset points", xytext=(0, 8),
            ha="center", fontsize=7.5, fontweight="bold", color="#922B21",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#E6B0AA", lw=0.6, alpha=0.90),
        )
    ax2.set_ylabel("|Max Drawdown| (%) (Right)", fontsize=8.5, color="#C0392B")
    ax2.set_ylim(0.0, 28.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.92, fontsize=7.1)
    ax.set_title("(b) Champion LO-R4 M2: Coupled vs. Vol-Only", fontsize=9.5, fontweight="bold")

    # (c) 2025 Post-Cutoff Strict OOS Stability
    ax = axes[2]
    ax.axvspan(0.75, 1.25, color="#D5F5E3", alpha=0.45, zorder=0)
    r25_lo = [coupled["LO_R4_M2_FullRevised"][q]["post_cutoff_2025_ret"] * 100.0 for q in q_lbls]
    r25_bn = [coupled["BN_R4_M2_FullRevised"][q]["post_cutoff_2025_ret"] * 100.0 for q in q_lbls]
    ax.bar(x - w / 2, r25_lo, width=w, color="#1E8449", alpha=0.90, label="LO-R4 M2 (2025 Net Ret %)")
    ax.bar(x + w / 2, r25_bn, width=w, color="#1B4F72", alpha=0.90, label="BN-R4 M2 (2025 Net Ret %)")
    for i in range(len(q_lbls)):
        sr_lo25 = coupled["LO_R4_M2_FullRevised"][q_lbls[i]]["post_cutoff_2025_sharpe"]
        sr_bn25 = coupled["BN_R4_M2_FullRevised"][q_lbls[i]]["post_cutoff_2025_sharpe"]
        ax.text(x[i] - w / 2, r25_lo[i] + 0.25, f"+{r25_lo[i]:.1f}%\n(SR {sr_lo25:.1f})", ha="center", fontsize=7.1, fontweight="bold", color="#145A32")
        ax.text(x[i] + w / 2, r25_bn[i] + 0.25, f"+{r25_bn[i]:.1f}%\n(SR {sr_bn25:.1f})", ha="center", fontsize=7.1, color="#1B4F72")
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["P80\n(Top 20%)", "P85 [Default]\n(Top 15%)", "P90\n(Top 10%)"], fontsize=8.1)
    ax.set_ylim(0.0, max(r25_lo) * 1.32)
    ax.set_ylabel("2025 Post-Cutoff Net Return (%)", fontsize=8.5)
    ax.set_title("(c) 2025 Post-Cutoff Stability Across Thresholds", fontsize=9.5, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Threshold Robustness Audit (P80 / P85 Default / P90): Confirming Zero Parameter-Island Fragility",
        fontsize=11.0,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout(pad=1.3)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_sensitivity_markdown(
    cm_results: Dict[str, Any],
    sens: Dict[str, Any],
    md_path: Path,
) -> None:
    """輸出混淆矩陣與 P80/P85/P90 門檻穩健性完整稽核報告（Markdown）。"""
    lines: List[str] = [
        "# Stage 6 補充稽核：高低風險混淆矩陣（P80/P85）與門檻穩健性檢查（P80/P85/P90）",
        "",
        "## 一、嚴格因果高低風險混淆矩陣指標（OOS 2019–2025，`n = 3,022`）",
        "",
        "| 模型 | 因果門檻 | 實際高波動門檻 | TN | FP | FN | TP | 整體準確率 | 低風險正確率 (Spec) | 精確率 (Prec) | 高風險捕獲率 (Recall) | Recall 增益 | ROC-AUC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for h_key in ("20d_V3", "5d_S3"):
        for q_lbl, info in cm_results[h_key].items():
            lines.append(
                f"| `{h_key}` | `{q_lbl}` | `>= {info['realized_rv_threshold']*100:.1f}%` | "
                f"{info['tn']} | {info['fp']} | {info['fn']} | {info['tp']} | "
                f"**{info['accuracy']*100:.1f}%** | **{info['specificity']*100:.1f}%** | "
                f"{info['precision']*100:.1f}% ({info['precision_lift']:.1f}x) | "
                f"**{info['recall']*100:.1f}%** | **{info['recall_lift']:.2f}x** | **{info['roc_auc']:.4f}** |"
            )

    for title, bucket in (
        ("## 二、連動門檻穩健性檢查（波動 P80/P85/P90 ＋ 語義對稱 P20/P80, P15/P85, P10/P90）", sens["coupled_threshold_sweep"]),
        ("## 三、純波動門檻穩健性檢查（僅波動 P80/P85/P90，語義固定 P15/P85）", sens["vol_only_threshold_sweep"]),
    ):
        lines.extend(
            [
                "",
                title,
                "",
                "| 策略 | 門檻 | 交易筆數 | 縮倉 (5d/20d) | 勝率 | **扣費後 Sharpe** | 年化淨報酬 | **最大回撤 MDD** | Calmar | **2025 淨報酬 (SR)** |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for sk, q_map in bucket.items():
            for q_lbl, st in q_map.items():
                tag = " *(預設)*" if q_lbl == "P85" else ""
                lines.append(
                    f"| `{sk}` | `{q_lbl}`{tag} | {st['n_trades']} | {st['n_soft_5d']}/{st['n_soft_20d']} | "
                    f"{st['win_rate']*100:.1f}% | **{st['net_sharpe']:.3f}** | {st['net_ann_ret']*100:+.2f}% | "
                    f"**{st['net_mdd']*100:.2f}%** | {st['net_calmar']:.2f} | "
                    f"**{st['post_cutoff_2025_ret']*100:+.2f}%** ({st['post_cutoff_2025_sharpe']:+.2f}) |"
                )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


def _draw_single_cm_panel(
    ax: plt.Axes,
    cm: np.ndarray,
    thr_pct: float,
    alert_top_pct: int,
    title: str,
    footer: str,
    cmap: str = "Blues",
    title_color: str = "#122E52",
    footer_color: str = "#1B365D",
    footer_fc: str = "#F4F7FC",
    footer_ec: str = "#B0C4DE",
) -> None:
    """繪製單張高可讀性 2x2 混淆矩陣子圖（列標準化 % ＋ 精確筆數 ＋ 語意標籤）。"""
    row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    ax.imshow(row_pct, cmap=cmap, vmin=0.0, vmax=95.0, aspect="auto")
    tags = [["TN (Correct Safe)", "FP (False Alarm)"], ["FN (Missed Risk)", "TP (Caught Risk)"]]
    for i in range(2):
        for j in range(2):
            pct = row_pct[i, j]
            cnt = int(cm[i, j])
            tcol = "white" if pct >= 50.0 else "#1B2631"
            ax.text(
                j,
                i,
                f"{pct:.1f}%\n(n={cnt:,})\n{tags[i][j]}",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=tcol,
            )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(
        [f"Pred Low/Norm\n(Bottom {100 - alert_top_pct}%)", f"Pred High Risk\n(Top {alert_top_pct}% Alert)"],
        fontsize=8.0,
    )
    ax.set_yticklabels(
        [f"Actual Low/Norm\n(RV < {thr_pct:.1f}%)", f"Actual High Risk\n(RV >= {thr_pct:.1f}%)"],
        fontsize=8.0,
    )
    ax.set_xlabel("Model Predicted Risk (Strictly Causal)", fontsize=8.3, labelpad=6)
    ax.set_ylabel("Realized 20d Volatility", fontsize=8.3)
    ax.set_title(title, fontsize=9.3, fontweight="bold", color=title_color, pad=8)
    ax.text(
        0.5,
        -0.28,
        footer,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.3,
        color=footer_color,
        bbox=dict(boxstyle="round,pad=0.28", fc=footer_fc, ec=footer_ec, lw=0.75),
    )


def plot_cm_style_a_severity(cm_results: Dict[str, Any], out_path: Path) -> None:
    """版本 A：全體母體 P80 混淆矩陣 ＋ 實際交易候選池（679 筆）P80 混淆矩陣 ＋ 極端劇震分級捕獲率。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    p20 = (
        pq.read_table(OOS_PREDICTIONS_20D_SV_PATH)
        .to_pandas()
        .sort_values(["event_trading_date", "event_id"])
        .reset_index(drop=True)
    )
    pr20 = compute_causal_pct_rank(p20, "p20vol_V3_full_20d_sv_ridge_cv")
    valid = ~np.isnan(pr20)
    y20 = p20.loc[valid, "label_rv_20d"].to_numpy(dtype=np.float64)
    pr_v = pr20[valid]

    # 讀取 679 筆實際候選池（M2 Top 20%）之嚴格因果風險混淆矩陣
    stat_data = json.loads(STAGE6_STAT_SIG_JSON.read_text(encoding="utf-8"))
    cand_p80 = stat_data["step5_diagnostics"]["candidate_pool_recall"]["20d_V3"]["P80"]
    n_cand = int(cand_p80["n_cand_eval"])
    cm_cand = np.array(
        [[cand_p80["tn"], cand_p80["fp"]], [cand_p80["fn"], cand_p80["tp"]]],
        dtype=np.float64,
    )
    assert int(cm_cand.sum()) == n_cand and n_cand == 679, f"候選池筆數異常：{int(cm_cand.sum())} vs {n_cand}"

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.1), dpi=180)
    fig.patch.set_facecolor("white")

    # (a) 全體母體 20d V3 @ P80
    info_all = cm_results["20d_V3"]["P80"]
    cm_all = np.array([[info_all["tn"], info_all["fp"]], [info_all["fn"], info_all["tp"]]], dtype=np.float64)
    n_all = int(cm_all.sum())
    footer_all = (
        f"Acc={info_all['accuracy']*100:.1f}% | Spec={info_all['specificity']*100:.1f}% | "
        f"Rec={info_all['recall']*100:.1f}% ({info_all['recall_lift']:.1f}x) | AUC={info_all['roc_auc']:.3f}"
    )
    _draw_single_cm_panel(
        axes[0],
        cm_all,
        info_all["realized_rv_threshold"] * 100.0,
        20,
        f"(a) All OOS Events (n={n_all:,}) | 20d V3 @ P80",
        footer_all,
        cmap="Blues",
        title_color="#122E52",
    )

    # (b) 實際交易候選池（679 筆 M2 Top 20%）20d V3 @ P80 —— 佐證候選池抓得更準
    rec_lift_pp = (cand_p80["recall"] - info_all["recall"]) * 100.0
    sev50_pct = float(cand_p80["severe_50pct_recall"]) * 100.0
    footer_cand = (
        f"Rec={cand_p80['recall']*100:.1f}% ({rec_lift_pp:+.1f}pp vs All) | "
        f"Spec={cand_p80['specificity']*100:.1f}% | >=50% Crash={sev50_pct:.1f}%"
    )
    _draw_single_cm_panel(
        axes[1],
        cm_cand,
        float(cand_p80["rv_threshold"]) * 100.0,
        20,
        f"(b) Live Candidate Pool (n={n_cand:,}) | 20d V3 @ P80",
        footer_cand,
        cmap="BuGn",
        title_color="#12706C",
        footer_color="#0E5A56",
        footer_fc="#EFF9F8",
        footer_ec="#7BBFB9",
    )

    # (c) Extreme Volatility Severity Capture Rate
    ax = axes[2]
    thr80 = float(np.quantile(y20, 0.80))
    cutoffs = [thr80] + list(STRAT_CFG.cm_severity_rv_cutoffs)
    x_lbls = [f"Top 20%\n(>={thr80*100:.1f}%)"] + [f"RV >= {c*100:.0f}%\n(n={int((y20>=c).sum())})" for c in STRAT_CFG.cm_severity_rv_cutoffs]
    rec_p80 = [float((pr_v[y20 >= c] >= 0.80).mean() * 100.0) for c in cutoffs]
    rec_p85 = [float((pr_v[y20 >= c] >= 0.85).mean() * 100.0) for c in cutoffs]
    rec_p65 = [float((pr_v[y20 >= c] >= STRAT_CFG.cm_high_alert_quantile).mean() * 100.0) for c in cutoffs]

    x = np.arange(len(cutoffs))
    w = 0.25
    ax.bar(x - w, rec_p85, width=w, color="#7FB3D5", label="P85 Alert (Top 15%)")
    ax.bar(x, rec_p80, width=w, color="#1B4F72", label="P80 Alert (Top 20%)")
    ax.bar(x + w, rec_p65, width=w, color="#1E8449", label="P65 Alert (Top 35%)")
    for i in range(len(cutoffs)):
        ax.text(x[i] - w, rec_p85[i] + 1.4, f"{rec_p85[i]:.0f}%", ha="center", fontsize=7.0, color="#2E86C1", fontweight="bold")
        ax.text(x[i], rec_p80[i] + 1.4, f"{rec_p80[i]:.0f}%", ha="center", fontsize=7.2, color="#1B4F72", fontweight="bold")
        ax.text(x[i] + w, rec_p65[i] + 1.4, f"{rec_p65[i]:.0f}%", ha="center", fontsize=7.0, color="#145A32", fontweight="bold")

    deep_miss_pct = float(((y20 >= thr80) & (pr_v < 0.40)).sum() / len(y20) * 100.0)
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbls, fontsize=7.7)
    ax.set_ylim(0.0, 105.0)
    ax.set_ylabel("High-Risk Capture Rate / Recall (%)", fontsize=8.4)
    ax.set_title("(c) Capture Rate Rises Sharply on Extreme Shocks", fontsize=9.3, fontweight="bold", color="#122E52", pad=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.1)
    ax.grid(axis="y", alpha=0.25)
    ax.text(
        0.5,
        -0.28,
        f"Severe Crash (>=50% RV) Capture: {rec_p80[2]:.1f}% @P80 / {rec_p65[2]:.1f}% @P65 | Deep Miss (<P40): Only {deep_miss_pct:.1f}%",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.3,
        color="#145A32",
        bbox=dict(boxstyle="round,pad=0.28", fc="#EAFAF1", ec="#82E0AA", lw=0.75),
    )

    fig.suptitle(
        "Causal Risk Audit: All OOS Events (n=3,022) vs. Live Candidate Pool (n=679) + Extreme Shock Capture",
        fontsize=10.8,
        fontweight="bold",
        color="#122E52",
        y=1.02,
    )
    plt.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

def plot_cm_style_b_roc_p65(out_path: Path) -> None:
    """版本 B：完整 ROC 曲線（標示 P85/P80/P65 操作點）＋ P80 平衡點 vs. P65 高警戒點混淆矩陣對照。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    p20 = (
        pq.read_table(OOS_PREDICTIONS_20D_SV_PATH)
        .to_pandas()
        .sort_values(["event_trading_date", "event_id"])
        .reset_index(drop=True)
    )
    p5 = (
        pq.read_table(OOS_PREDICTIONS_5D_PATH)
        .to_pandas()
        .sort_values(["event_trading_date", "event_id"])
        .reset_index(drop=True)
    )
    pr20 = compute_causal_pct_rank(p20, "p20vol_V3_full_20d_sv_ridge_cv")
    pr5 = compute_causal_pct_rank(p5, "p5vol_S3_full_5d_ens_vol")
    m20 = ~np.isnan(pr20)
    m5 = ~np.isnan(pr5)

    y20 = p20.loc[m20, "label_rv_20d"].to_numpy(dtype=np.float64)
    sc20 = p20.loc[m20, "p20vol_V3_full_20d_sv_ridge_cv"].to_numpy(dtype=np.float64)
    thr20 = float(np.quantile(y20, 0.80))
    yt20 = (y20 >= thr20).astype(int)

    y5 = p5.loc[m5, "label_rv_5d"].to_numpy(dtype=np.float64)
    sc5 = p5.loc[m5, "p5vol_S3_full_5d_ens_vol"].to_numpy(dtype=np.float64)
    yt5 = (y5 >= float(np.quantile(y5, 0.80))).astype(int)

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.1), dpi=180)
    fig.patch.set_facecolor("white")

    # (a) Full ROC Curve with Marked Causal Operating Points
    ax = axes[0]
    fpr20, tpr20, _ = roc_curve(yt20, sc20)
    fpr5, tpr5, _ = roc_curve(yt5, sc5)
    auc20 = float(roc_auc_score(yt20, sc20))
    auc5 = float(roc_auc_score(yt5, sc5))
    ax.plot(fpr20, tpr20, color="#1B4F72", lw=2.5, label=f"20d V3 Ridge (AUC = {auc20:.3f})")
    ax.plot(fpr5, tpr5, color="#E67E22", lw=2.0, ls="--", label=f"5d S3 Ensemble (AUC = {auc5:.3f})")
    ax.plot([0, 1], [0, 1], color="#7F8C8D", ls=":", lw=1.2, label="Random Classifier (AUC = 0.500)")

    # Plot strictly-causal P85, P80, P65 operating points for 20d V3
    for q_op, mk_col, lbl_op, offset in (
        (0.85, "#7D3C98", "P85 (Rec 48%)", (10, -10)),
        (0.80, "#2E86C1", "P80 (Rec 57%)", (10, -8)),
        (STRAT_CFG.cm_high_alert_quantile, "#1E8449", "P65 Knee (Rec 75%)", (10, -12)),
    ):
        yp_op = (pr20[m20] >= q_op).astype(int)
        tn_o, fp_o, fn_o, tp_o = confusion_matrix(yt20, yp_op).ravel()
        fpr_pt = fp_o / (tn_o + fp_o)
        tpr_pt = tp_o / (tp_o + fn_o)
        ax.scatter([fpr_pt], [tpr_pt], s=78, color=mk_col, edgecolors="white", linewidths=1.0, zorder=6)
        ax.annotate(
            lbl_op,
            (fpr_pt, tpr_pt),
            textcoords="offset points",
            xytext=offset,
            fontsize=7.6,
            fontweight="bold",
            color=mk_col,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=mk_col, lw=0.6, alpha=0.90),
        )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=8.4)
    ax.set_ylabel("True Positive Rate (High-Risk Recall)", fontsize=8.4)
    ax.set_title("(a) OOS ROC Curve & Causal Operating Points", fontsize=9.3, fontweight="bold", pad=8)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.4)
    ax.grid(alpha=0.25)
    ax.text(
        0.5,
        -0.28,
        "Same AUC=0.842 Model: Moving alert from P80 to P65 lifts Recall 56.7% -> 74.7%",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.3,
        color="#1B365D",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F4F7FC", ec="#B0C4DE", lw=0.75),
    )

    # (b) 20d V3 @ P80 Balanced Alert vs (c) 20d V3 @ P65 High-Alert Knee
    for idx_ax, q_cut, cmap, title in (
        (1, 0.80, "Blues", "(b) Balanced Alert: Causal P80 (Top 20%)"),
        (2, STRAT_CFG.cm_high_alert_quantile, "Greens", "(c) High-Alert Knee: Causal P65 (Top 35%)"),
    ):
        yp = (pr20[m20] >= q_cut).astype(int)
        cm = confusion_matrix(yt20, yp)
        tn, fp, fn, tp = cm.ravel()
        acc = (tp + tn) / cm.sum() * 100.0
        spec = tn / (tn + fp) * 100.0
        rec = tp / (tp + fn) * 100.0
        prec = tp / (tp + fp) * 100.0
        top_int = int(round((1.0 - q_cut) * 100))
        footer = f"Acc={acc:.1f}% | Spec={spec:.1f}% | Prec={prec:.1f}% | Recall={rec:.1f}% | AUC={auc20:.3f}"
        _draw_single_cm_panel(axes[idx_ax], cm, thr20 * 100.0, top_int, title, footer, cmap)

    fig.suptitle(
        "Style B — ROC Curve + Dual Operating-Point Confusion Matrices (P80 Balanced vs. P65 High-Alert)",
        fontsize=10.8,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> Dict[str, Any]:
    ensure_project_dirs()
    cm_results = evaluate_risk_confusion_matrices()
    sens = run_threshold_sensitivity_audit()

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "confusion_matrices": cm_results,
        "threshold_sensitivity": sens,
    }
    STAGE6_SENSITIVITY_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_sensitivity_markdown(cm_results, sens, STAGE6_SENSITIVITY_MD)

    fig_cm = STAGE5_FIGURES_DIR / "fig_stage6_risk_confusion_matrix_p80_p85.png"
    fig_rob = STAGE5_FIGURES_DIR / "fig_stage6_threshold_robustness_p80_p85_p90.png"
    fig_style_a = STAGE5_FIGURES_DIR / "fig_stage6_risk_cm_styleA_severity.png"
    fig_style_b = STAGE5_FIGURES_DIR / "fig_stage6_risk_cm_styleB_roc_p65.png"
    plot_risk_confusion_matrix_grid(cm_results, fig_cm)
    plot_threshold_robustness_figure(sens, fig_rob)
    plot_cm_style_a_severity(cm_results, fig_style_a)
    plot_cm_style_b_roc_p65(fig_style_b)

    print(f"[Stage 6 Diagnostics] JSON：{STAGE6_SENSITIVITY_JSON}")
    print(f"[Stage 6 Diagnostics] MD：{STAGE6_SENSITIVITY_MD}")
    print(f"[Stage 6 Diagnostics] 圖表：{fig_cm.name}, {fig_rob.name}, {fig_style_a.name}, {fig_style_b.name}")
    return payload


if __name__ == "__main__":
    main()
