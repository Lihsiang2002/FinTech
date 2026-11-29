"""5 日預測視窗（Post-Event 5d）雙任務評估、跨期程對照（5d vs 10d vs 20d）與 TreeSHAP 分析。

嚴格遵守 AGENTS.md：
1. 僅評估嚴格 Expanding Walk-Forward 樣本外預測（2019–2025，含 2025 Post-Cutoff 獨立期間）。
2. 聚焦於超額報酬排序力（RankIC / ICIR / 分位單調性）與波動率風險預警力（QLIKE / ROC-AUC / 極端波動捕獲）。
3. 重用 Stage 5B 核心計量函式避免重複造輪子，產出 JSON 數據、Markdown 報告與比較圖表。
"""

from __future__ import annotations

import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap
from sklearn.metrics import roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    ABLATION_SETS,
    MODEL_CFG,
    MODEL_DATASET_PATH,
    OOS_PREDICTIONS_PATH,
    QUANT_CFG,
    STAGE5_5D_METRICS_JSON,
    STAGE5_5D_REPORT_MD,
    STAGE5_FIGURES_DIR,
    ensure_project_dirs,
)

wf_mod = importlib.import_module("src.07_train_walkforward")
bt_mod = importlib.import_module("src.08_backtest_and_explain")


def compute_decile_summary(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str,
    n_bins: int = 10,
) -> Dict[str, Dict[str, float]]:
    """按日曆季橫斷面分位計算各組平均預測值、平均實際超額報酬與正報酬比例（與 20d 報告口徑完全一致）。"""
    sub = df[["cal_year", "cal_quarter", pred_col, target_col]].dropna().copy()
    sub["bin"] = sub.groupby(["cal_year", "cal_quarter"])[pred_col].transform(
        lambda s: pd.qcut(s.rank(method="first"), q=n_bins, labels=False) + 1
    )
    prefix = "D" if n_bins == 10 else "Q"
    out: Dict[str, Dict[str, float]] = {}
    for b, g in sub.groupby("bin"):
        out[f"{prefix}{int(b)}"] = {
            "n": int(len(g)),
            "pred_pct": round(float(g[pred_col].mean() * 100.0), 3),
            "real_pct": round(float(g[target_col].mean() * 100.0), 3),
            "pos_rate_pct": round(float((g[target_col] > 0).mean() * 100.0), 2),
        }
    return out


def compute_extreme_vol_capture(
    df: pd.DataFrame,
    pred_rv_col: str,
    real_rv_col: str = "label_rv_5d",
    extreme_threshold: float = 0.60,
) -> Dict[str, float]:
    """檢驗對事後極端波動事件（真實年化 RV >= 60%）之事前預警水位與前 20% 警戒命中率。"""
    sub = df[[pred_rv_col, real_rv_col]].dropna()
    pred_top20_thr = float(sub[pred_rv_col].quantile(0.80))
    ext = sub[sub[real_rv_col] >= extreme_threshold]
    if ext.empty:
        return {"n_extreme": 0}
    return {
        "n_extreme": int(len(ext)),
        "pred_top20_threshold": round(pred_top20_thr, 4),
        "mean_realized_rv": round(float(ext[real_rv_col].mean()), 4),
        "mean_predicted_rv": round(float(ext[pred_rv_col].mean()), 4),
        "pct_flagged_top20": round(float((ext[pred_rv_col] >= pred_top20_thr).mean()), 4),
        "pct_pred_over_35pct": round(float((ext[pred_rv_col] >= 0.35).mean()), 4),
    }


def compute_5d_treeshap_top12() -> Dict[str, List[List[Any]]]:
    """以 2016–2023 訓練淺樹模型並於 2024–2025 嚴格 OOS 計算 5d 雙任務 TreeSHAP 前 12 特徵。"""
    df = pq.read_table(MODEL_DATASET_PATH).to_pandas()
    df = df.sort_values(["event_trading_date", "symbol", "event_id"]).reset_index(drop=True)
    prep_mat, qa_mat = wf_mod.load_aligned_embedding_matrices(df["event_id"].astype(str).tolist())

    cal_yr = pd.to_datetime(df["event_trading_date"]).dt.year
    test_mask = cal_yr >= 2024
    test_min_entry = str(df.loc[test_mask, "event_trading_date"].min())
    train_mask = (cal_yr <= 2023) & (df["post_5d_date"] < test_min_entry)

    tr_idx = np.flatnonzero(train_mask.to_numpy())
    te_idx = np.flatnonzero(test_mask.to_numpy())
    fcols = wf_mod.resolve_ablation_features("M3_full_multimodal", exclude_close_only=False)

    pre = wf_mod.InWindowPreprocessor(use_embed_svd=True)
    X_tr_tree, _ = pre.fit_transform(df.iloc[tr_idx][fcols], prep_mat[tr_idx], qa_mat[tr_idx])
    X_te_tree, _ = pre.transform(df.iloc[te_idx][fcols], prep_mat[te_idx], qa_mat[te_idx])
    feat_names = pre.feature_names_

    out: Dict[str, List[List[Any]]] = {}
    for key, target_col, params in (
        ("return_5d", "label_excess_ret_5d", MODEL_CFG.lgb_ret_params),
        ("volatility_5d", "label_log_rv_5d", MODEL_CFG.lgb_vol_params),
    ):
        y_tr = df.iloc[tr_idx][target_col].to_numpy(dtype=np.float64)
        if key == "return_5d":
            lo, hi = np.quantile(y_tr, [MODEL_CFG.winsor_lower_q, MODEL_CFG.winsor_upper_q])
            y_tr = np.clip(y_tr, lo, hi)
        model = lgb.LGBMRegressor(**params)
        model.fit(X_tr_tree, y_tr)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_te_tree)
        mean_abs = np.abs(sv).mean(axis=0)
        top_idx = np.argsort(mean_abs)[::-1][:12]
        out[key] = [[feat_names[i], round(float(mean_abs[i]), 5)] for i in top_idx]
    return out


def plot_5d_comparison_figure(oos_df: pd.DataFrame, metrics: Dict[str, Any], out_path: Path) -> None:
    """產出 2x2 綜合圖表：5d 消融對照、十分位單調性、5d 波動率預警與 5d/10d/20d 跨期程對比。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    fig.patch.set_facecolor("white")

    # (a) 5d vs 20d Return Ablation RankIC (Ridge)
    ax = axes[0, 0]
    labels = ["M0\nQuant", "M1\n+LLM", "M2\n+Embed", "M3\nFull"]
    abls = list(ABLATION_SETS.keys())
    ic_5d = [metrics["ablation_5d"][a]["rank_ic"]["mean_ic"] for a in abls]
    ic_20d = [metrics["horizon_ablation_20d"][a]["mean_ic"] for a in abls]
    x = np.arange(len(abls))
    w = 0.35
    b1 = ax.bar(x - w / 2, ic_5d, width=w, color="#2E86AB", label="5d Horizon (Purge 5d)")
    b2 = ax.bar(x + w / 2, ic_20d, width=w, color="#1B365D", alpha=0.85, label="20d Horizon (Purge 20d)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 0.002 if h >= 0 else -0.002
            ax.text(bar.get_x() + bar.get_width() / 2, h + offset, f"{h:+.4f}", ha="center", va=va, fontsize=8)
    ax.axhline(0.0, color="#666666", lw=0.8, ls="--")
    ax.set_ylim(-0.004, 0.078)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Quarterly Mean RankIC (OOS 2019-2025)", fontsize=9)
    ax.set_title("(a) Excess Return Ablation: 5d vs. 20d (L2-Ridge)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=8.3)
    ax.grid(axis="y", alpha=0.25)

    # (b) 5d Decile Realized Excess Return: M0 vs M3
    ax = axes[0, 1]
    d_m0 = metrics["decile_5d_m0"]
    d_m3 = metrics["decile_5d_m3"]
    d_keys = [f"D{i}" for i in range(1, 11)]
    x_d = np.arange(10)
    ax.bar(x_d - 0.19, [d_m0[k]["real_pct"] for k in d_keys], width=0.38, color="#8C9BA5", label="M0: Quant + EPS")
    ax.bar(x_d + 0.19, [d_m3[k]["real_pct"] for k in d_keys], width=0.38, color="#D1495B", label="M3: Full Multimodal")
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.set_xticks(x_d)
    ax.set_xticklabels(d_keys, fontsize=8.5)
    ax.set_ylabel("Realized Mean 5d Excess Return (%)", fontsize=9)
    ax.set_title("(b) 5d Excess Return Decile Monotonicity (M0 vs. M3)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # (c) 5d Volatility Top-20% ROC Curve (M0 vs M3)
    ax = axes[1, 0]
    y_true = oos_df["label_rv_5d"].to_numpy(dtype=np.float64)
    thr_5d = float(np.quantile(y_true, 0.80))
    y_bin = (y_true >= thr_5d).astype(int)
    for abl, cname, col, ls in (
        ("M0_quant_base", "M0 Quant", "#556B7D", "--"),
        ("M3_full_multimodal", "M3 Full Multimodal", "#C0392B", "-"),
    ):
        y_pred = oos_df[f"pred_rv5_{abl}_ens"].to_numpy(dtype=np.float64)
        fpr, tpr, _ = roc_curve(y_bin, y_pred)
        auc = metrics["ablation_5d"][abl]["volatility_ens"]["high_vol_roc_auc"]
        ax.plot(fpr, tpr, color=col, ls=ls, lw=2.0, label=f"{cname} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#AAAAAA", ls=":", lw=1.0)
    ax.set_xlabel("False Positive Rate", fontsize=9)
    ax.set_ylabel("True Positive Rate", fontsize=9)
    ax.set_title(f"(c) 5d High-Volatility Warning ROC (RV >= {thr_5d*100:.1f}%)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    # (d) Cross-Horizon Summary: 5d vs 10d vs 20d (Return ICIR & Vol ROC-AUC)
    ax = axes[1, 1]
    horizons = ["5d", "10d", "20d"]
    xh = np.arange(3)
    icir_m0 = [metrics["horizon_compare"][h]["M0"]["ret_icir"] for h in horizons]
    icir_m3 = [metrics["horizon_compare"][h]["M3"]["ret_icir"] for h in horizons]
    ax.plot(xh, icir_m0, marker="o", lw=2.0, color="#556B7D", ls="--", label="Return ICIR: M0 Quant")
    ax.plot(xh, icir_m3, marker="s", lw=2.4, color="#2E86AB", label="Return ICIR: M3 Multimodal")
    for i in range(3):
        ax.annotate(f"{icir_m0[i]:+.3f}", (xh[i], icir_m0[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#556B7D")
        ax.annotate(f"{icir_m3[i]:+.3f}", (xh[i], icir_m3[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#2E86AB", fontweight="bold")
    ax.set_xlim(-0.35, 2.42)
    ax.set_ylim(-0.08, 0.58)
    ax.set_xticks(xh)
    ax.set_xticklabels(["5d\n(1 Week)", "10d\n(2 Weeks)", "20d\n(1 Month)"], fontsize=9)
    ax.set_ylabel("Quarterly Return ICIR (Left)", fontsize=9, color="#1B365D")
    ax.axhline(0.0, color="#999999", lw=0.7, ls=":")
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    auc_m3 = [metrics["horizon_compare"][h]["M3"]["vol_auc"] for h in horizons]
    ax2.plot(xh, auc_m3, marker="^", lw=2.0, color="#C0392B", label="Vol ROC-AUC: M3 (Right)")
    for i in range(3):
        ax2.annotate(f"{auc_m3[i]:.3f}", (xh[i], auc_m3[i]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#C0392B")
    ax2.set_ylim(0.70, 0.90)
    ax2.set_ylabel("High-Vol ROC-AUC (Right)", fontsize=9, color="#C0392B")
    ax.set_title("(d) Signal Horizon Dynamics: 5d vs. 10d vs. 20d", fontsize=10.5, fontweight="bold")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.9, fontsize=8)

    plt.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_5d_evaluation() -> Dict[str, Any]:
    """執行 5 日預測視窗完整樣本外評估、跨期程對照與報告輸出。"""
    ensure_project_dirs()
    oos_df = pq.read_table(OOS_PREDICTIONS_PATH).to_pandas()
    post_2025 = oos_df[oos_df["cal_year"] >= QUANT_CFG.post_cutoff_start_year].copy()

    ablation_5d: Dict[str, Any] = {}
    post_2025_5d: Dict[str, Any] = {}
    horizon_ablation_20d: Dict[str, Any] = {}

    for abl in ABLATION_SETS:
        # 5d 報酬（主模型 Ridge + 全部子模型）
        ic_ridge = bt_mod.compute_quarterly_rank_ic(oos_df, f"pred_ret5_{abl}_ridge", "label_excess_ret_5d")
        sub_ic = {
            m: bt_mod.compute_quarterly_rank_ic(oos_df, f"pred_ret5_{abl}_{m}", "label_excess_ret_5d")["mean_ic"]
            for m in ("ridge", "lgb", "xgb", "ens")
        }
        sub_icir = {
            m: bt_mod.compute_quarterly_rank_ic(oos_df, f"pred_ret5_{abl}_{m}", "label_excess_ret_5d")["icir"]
            for m in ("ridge", "lgb", "xgb", "ens")
        }
        # 5d 波動率（Ridge / LGB / Ensemble）
        vol_ridge = bt_mod.evaluate_volatility_predictions(oos_df, f"pred_rv5_{abl}_ridge", "label_rv_5d")
        vol_lgb = bt_mod.evaluate_volatility_predictions(oos_df, f"pred_rv5_{abl}_lgb", "label_rv_5d")
        vol_ens = bt_mod.evaluate_volatility_predictions(oos_df, f"pred_rv5_{abl}_ens", "label_rv_5d")
        ext_cap = compute_extreme_vol_capture(oos_df, f"pred_rv5_{abl}_ens", "label_rv_5d")

        ablation_5d[abl] = {
            "rank_ic": ic_ridge,
            "sub_model_ic": sub_ic,
            "sub_model_icir": sub_icir,
            "quintiles": compute_decile_summary(oos_df, f"pred_ret5_{abl}_ridge", "label_excess_ret_5d", n_bins=5),
            "volatility_ridge": vol_ridge,
            "volatility_lgb": vol_lgb,
            "volatility_ens": vol_ens,
            "extreme_vol_60pct": ext_cap,
        }

        # 2025 Post-Cutoff 獨立期間
        post_2025_5d[abl] = {
            "rank_ic": bt_mod.compute_quarterly_rank_ic(post_2025, f"pred_ret5_{abl}_ridge", "label_excess_ret_5d"),
            "sub_model_ic": {
                m: bt_mod.compute_quarterly_rank_ic(post_2025, f"pred_ret5_{abl}_{m}", "label_excess_ret_5d")["mean_ic"]
                for m in ("ridge", "lgb", "xgb", "ens")
            },
            "volatility_ens": bt_mod.evaluate_volatility_predictions(post_2025, f"pred_rv5_{abl}_ens", "label_rv_5d"),
        }

        horizon_ablation_20d[abl] = bt_mod.compute_quarterly_rank_ic(
            oos_df, f"pred_ret20_{abl}_ridge", "label_excess_ret_20d"
        )

    # 5d Open(t=0) 敏感度對照（排除 event_day_close_only）
    open_entry_5d = {
        abl: bt_mod.compute_quarterly_rank_ic(oos_df, f"pred_open_ret5_{abl}_ridge", "label_open_excess_ret_5d")
        for abl in ("M0_quant_base", "M3_full_multimodal")
    }

    # 跨期程直接對照（5d vs 10d vs 20d，M0 vs M3）
    horizon_compare: Dict[str, Any] = {}
    for h in (5, 10, 20):
        h_key = f"{h}d"
        horizon_compare[h_key] = {}
        for short_name, abl in (("M0", "M0_quant_base"), ("M3", "M3_full_multimodal")):
            ret_col = f"pred_ret{h}_{abl}_ridge"
            rv_col = f"pred_rv{h}_{abl}_ens"
            ic_m = bt_mod.compute_quarterly_rank_ic(oos_df, ret_col, f"label_excess_ret_{h}d")
            vol_m = bt_mod.evaluate_volatility_predictions(oos_df, rv_col, f"label_rv_{h}d")
            q_m = compute_decile_summary(oos_df, ret_col, f"label_excess_ret_{h}d", n_bins=5)
            horizon_compare[h_key][short_name] = {
                "ret_mean_ic": ic_m["mean_ic"],
                "ret_icir": ic_m["icir"],
                "ret_pos_q_rate": ic_m["pos_ic_rate"],
                "q5_real_pct": q_m["Q5"]["real_pct"],
                "q1_real_pct": q_m["Q1"]["real_pct"],
                "q5_minus_q1_pct": round(q_m["Q5"]["real_pct"] - q_m["Q1"]["real_pct"], 3),
                "vol_qlike": vol_m["qlike"],
                "vol_rank_ic": vol_m["rank_ic"],
                "vol_auc": vol_m["high_vol_roc_auc"],
                "vol_top20_bot20_ratio": vol_m["pred_top20_vs_bot20_rv_ratio"],
            }

    # 分年度 & 分 VIX 市場狀態之 5d 預測表現（M3）
    yearly_5d: List[Dict[str, Any]] = []
    for yr, grp in oos_df.groupby("cal_year"):
        ic_y = bt_mod.compute_quarterly_rank_ic(grp, "pred_ret5_M3_full_multimodal_ridge", "label_excess_ret_5d")
        vol_y = bt_mod.evaluate_volatility_predictions(grp, "pred_rv5_M3_full_multimodal_ens", "label_rv_5d")
        yearly_5d.append(
            {
                "year": int(yr),
                "n_events": int(len(grp)),
                "ret_rank_ic": ic_y["mean_ic"],
                "vol_qlike": vol_y["qlike"],
                "vol_rank_ic": vol_y["rank_ic"],
                "vol_auc": vol_y["high_vol_roc_auc"],
            }
        )

    vix_regimes_5d: List[Dict[str, Any]] = []
    for name, mask in (
        ("Low VIX (<18)", oos_df["pre_vix_close"] < 18.0),
        ("Normal VIX (18-25)", (oos_df["pre_vix_close"] >= 18.0) & (oos_df["pre_vix_close"] < 25.0)),
        ("High VIX (>=25)", oos_df["pre_vix_close"] >= 25.0),
    ):
        sub = oos_df[mask]
        ret_ic = float(sub["pred_ret5_M3_full_multimodal_ridge"].rank().corr(sub["label_excess_ret_5d"].rank()))
        vol_m = bt_mod.evaluate_volatility_predictions(sub, "pred_rv5_M3_full_multimodal_ens", "label_rv_5d")
        vix_regimes_5d.append(
            {
                "regime": name,
                "n_events": int(len(sub)),
                "ret_rank_ic": round(ret_ic, 4),
                "vol_qlike": vol_m["qlike"],
                "vol_rank_ic": vol_m["rank_ic"],
                "vol_auc": vol_m["high_vol_roc_auc"],
            }
        )

    treeshap_5d = compute_5d_treeshap_top12()

    metrics: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "horizon_days": 5,
        "oos_n_events": int(len(oos_df)),
        "post_cutoff_2025_n_events": int(len(post_2025)),
        "ablation_5d": ablation_5d,
        "post_cutoff_2025_5d": post_2025_5d,
        "open_entry_5d": open_entry_5d,
        "decile_5d_m0": compute_decile_summary(oos_df, "pred_ret5_M0_quant_base_ridge", "label_excess_ret_5d", 10),
        "decile_5d_m3": compute_decile_summary(oos_df, "pred_ret5_M3_full_multimodal_ridge", "label_excess_ret_5d", 10),
        "horizon_ablation_20d": horizon_ablation_20d,
        "horizon_compare": horizon_compare,
        "yearly_5d_m3": yearly_5d,
        "vix_regimes_5d_m3": vix_regimes_5d,
        "treeshap_5d_top12": treeshap_5d,
    }

    STAGE5_5D_METRICS_JSON.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    fig_path = STAGE5_FIGURES_DIR / "fig_5d_vs_20d_prediction.png"
    plot_5d_comparison_figure(oos_df, metrics, fig_path)
    write_5d_markdown_report(metrics, STAGE5_5D_REPORT_MD)

    print(f"[5d Eval] 指標 JSON 已輸出：{STAGE5_5D_METRICS_JSON}")
    print(f"[5d Eval] 報告 MD 已輸出：{STAGE5_5D_REPORT_MD}")
    print(f"[5d Eval] 比較圖表已輸出：{fig_path}")
    return metrics


def write_5d_markdown_report(m: Dict[str, Any], md_path: Path) -> None:
    """產出 5 日預測視窗實驗結果摘要報告（Markdown）。"""
    lines: List[str] = [
        "# 法說會後 5 日（5d Horizon）超額報酬與波動率預測實驗報告",
        "",
        f"- **產出時間 (UTC)**：`{m['generated_at_utc']}`",
        f"- **嚴格 OOS 樣本**：`2019–2025` 日曆年共 `{m['oos_n_events']:,}` 場（其中 2025 Post-Cutoff 共 `{m['post_cutoff_2025_n_events']}` 場），硬性 `5d Purge Gap`（`train_max_exit_5d < test_min_entry`）。",
        "- **嚴格可交易定義**：`Close(t=0) -> Close(t+5)` 超額報酬與 `r(t+1)..r(t+5)` 年化已實現波動率（完全排除事件日隔夜跳空）。",
        "",
        "## 一、任務 A：5 日超額報酬消融對照（OOS 2019–2025 vs 2025 Post-Cutoff）",
        "",
        "| 消融模型 | Ridge 季度 RankIC | IC Std | ICIR | 正 IC 季比 | LGB IC | XGB IC | Ens IC | 2025 Post-Cutoff IC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for abl, d in m["ablation_5d"].items():
        ic = d["rank_ic"]
        sub = d["sub_model_ic"]
        p25 = m["post_cutoff_2025_5d"][abl]["rank_ic"]["mean_ic"]
        lines.append(
            f"| `{abl}` | **{ic['mean_ic']:+.4f}** | {ic['std_ic']:.4f} | **{ic['icir']:+.3f}** | "
            f"{ic['pos_ic_rate']*100:.1f}% | {sub['lgb']:+.4f} | {sub['xgb']:+.4f} | {sub['ens']:+.4f} | **{p25:+.4f}** |"
        )

    lines.extend(
        [
            "",
            "## 二、任務 B：5 日事後已實現波動率消融對照（Ensemble）",
            "",
            "| 消融模型 | QLIKE (↓) | Spearman RankIC (↑) | 高波動 ROC-AUC (↑) | Top20/Bot20 倍數 | 極端波動(>=60%)捕捉率 | 2025 QLIKE | 2025 ROC-AUC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for abl, d in m["ablation_5d"].items():
        v = d["volatility_ens"]
        ext = d["extreme_vol_60pct"]
        v25 = m["post_cutoff_2025_5d"][abl]["volatility_ens"]
        cap = f"{ext.get('pct_flagged_top20', 0)*100:.1f}% (n={ext.get('n_extreme', 0)})"
        lines.append(
            f"| `{abl}` | **{v['qlike']:.5f}** | {v['rank_ic']:+.4f} | **{v['high_vol_roc_auc']:.4f}** | "
            f"{v['pred_top20_vs_bot20_rv_ratio']:.2f}x | {cap} | {v25['qlike']:.5f} | {v25['high_vol_roc_auc']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 三、跨期程總對照：5 日 vs. 10 日 vs. 20 日（M0 純量價 vs. M3 多模態）",
            "",
            "| 預測期程 | 模型 | 報酬 RankIC | 報酬 ICIR | Q5 實際超額 | Q1 實際超額 | Q5-Q1 利差 | 波動 QLIKE | 波動 RankIC | 波動 ROC-AUC |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for h_key in ("5d", "10d", "20d"):
        for short_name in ("M0", "M3"):
            r = m["horizon_compare"][h_key][short_name]
            lines.append(
                f"| **{h_key}** | `{short_name}` | {r['ret_mean_ic']:+.4f} | **{r['ret_icir']:+.3f}** | "
                f"{r['q5_real_pct']:+.2f}% | {r['q1_real_pct']:+.2f}% | {r['q5_minus_q1_pct']:+.2f}% | "
                f"{r['vol_qlike']:.5f} | {r['vol_rank_ic']:+.4f} | **{r['vol_auc']:.4f}** |"
            )

    lines.extend(
        [
            "",
            "## 四、TreeSHAP 歸因 Top 12（5d 雙任務，2016–2023 訓練 → 2024–2025 OOS）",
            "",
            "| 排名 | 5d 超額報酬 Top 特徵 | Mean |SHAP| | 5d 波動率 Top 特徵 | Mean |SHAP| |",
            "| :---: | :--- | :---: | :--- | :---: |",
        ]
    )
    ret_s = m["treeshap_5d_top12"]["return_5d"]
    vol_s = m["treeshap_5d_top12"]["volatility_5d"]
    for i in range(12):
        lines.append(f"| {i+1} | `{ret_s[i][0]}` | {ret_s[i][1]:.5f} | `{vol_s[i][0]}` | {vol_s[i][1]:.5f} |")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run_5d_evaluation()
