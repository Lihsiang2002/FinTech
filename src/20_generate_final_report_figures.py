"""產出期末學術報告（Group7_Final_Report）專用之淨化圖表（outputs/figures/report/）。

嚴格遵守 AGENTS.md：
1. 統一引用 src/config.py 設定與現有零洩漏樣本外資料，不覆寫原始資料或舊有圖表。
2. 修正四項圖表與正文一致性問題：
   - fig_macro_cycle.png：移除「Stage 3A/3B」開發代號，改為學術子圖編號 (a)/(b)。
   - fig_horizon_ab.png：僅保留跨期程消融與時間尺度演化兩聯圖，編號改為 (a)/(b) 並消除 20d 標籤重疊。
   - fig_stat_significance.png：移除主標題「Stage 6」開發代號。
   - fig_treeshap_v3_vol.png：對齊正文升級版 86 維 20d 波動模型 V3（含 13 項短週期微結構特徵），
     嚴守 20 日 Purge Gap 與 Fit-on-Train-Only 產出 2024–2025 OOS TreeSHAP 蜂群圖。
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    EMBED_DRIFT_FEATURES_PATH,
    LLM_FEATURES_PATH,
    MODEL_CFG,
    MODEL_DATASET_PATH,
    RAW_MACRO_INDEX_PATH,
    RAW_MARKET_OHLCV_PATH,
    SECTION_EMBEDDINGS_PATH,
    STAGE5_5D_METRICS_JSON,
    STAGE5_FIGURES_DIR,
    STAGE6_CHAMPION_BN_DAILY_CSV,
    STAGE6_STAT_SIG_JSON,
    ensure_project_dirs,
)

REPORT_FIG_DIR = STAGE5_FIGURES_DIR / "report"

wf_mod = importlib.import_module("src.07_train_walkforward")
sv_mod = importlib.import_module("src.12_eval_20d_shortvol_and_plots")
bt_mod = importlib.import_module("src.13_stage6_backtest")
sig_mod = importlib.import_module("src.16_stage6_stat_significance")


def generate_clean_macro_cycle(out_path: Path) -> None:
    """繪製 2016–2025 去識別化雙軌語義總經週期圖（學術標題 (a)/(b)，移除 Stage 3 代號）。"""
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
    ax1.annotate(
        "2020 COVID",
        xy=(2020, 64.36),
        xytext=(2017.7, 63.0),
        arrowprops={"arrowstyle": "->", "color": "#c0392b"},
        fontsize=8.5,
        fontweight="bold",
        color="#922b21",
    )
    ax1.annotate("2021 Boom", xy=(2021, 71.01), xytext=(2021.3, 71.2), fontsize=8.5, fontweight="bold", color="#1f618d")
    ax1.set_ylim(54.8, 72.3)
    ax1_r.set_ylim(42.6, 49.0)
    ax1.set_xticks(yrs)
    ax1.set_xlabel("Fiscal Year")
    ax1.set_ylabel("Optimism Score (0-100)")
    ax1_r.set_ylabel("Ambiguity Score (0-100)", color="#c0392b")
    ax1.set_title("(a) De-identified LLM Tone Cycle (4,412 Calls)", fontsize=10.8, fontweight="bold")
    lines_all = l1 + l2 + l3
    ax1.legend(lines_all, [x.get_label() for x in lines_all], loc="lower center", ncol=1, fontsize=7.8, frameon=True, framealpha=0.92)

    yrs_e = by_yr_emb["year"].to_numpy()
    ax2.plot(yrs_e, by_yr_emb["qoq_prep"], "o-", color="#8e44ad", lw=2.2, label="QoQ Prepared Drift")
    ax2.plot(yrs_e, by_yr_emb["c4_prep"], "s--", color="#2c3e50", lw=1.9, label="Drift vs. Trailing 4Q Centroid")
    ax2.plot(yrs_e[1:], by_yr_emb["yoy_prep"].iloc[1:], "^-", color="#d35400", lw=2.0, label="YoY Prepared Drift")
    ax2.axvspan(2019.6, 2020.4, color="#e74c3c", alpha=0.10)
    ax2.axvspan(2024.6, 2025.4, color="#f39c12", alpha=0.14)
    ax2.annotate(
        "2020 Peak",
        xy=(2020, 0.0959),
        xytext=(2017.8, 0.105),
        arrowprops={"arrowstyle": "->", "color": "#8e44ad"},
        fontsize=8.5,
        fontweight="bold",
        color="#6c3483",
    )
    ax2.annotate(
        "2025 Tariff Peak",
        xy=(2025, 0.1229),
        xytext=(2022.1, 0.120),
        arrowprops={"arrowstyle": "->", "color": "#d35400"},
        fontsize=8.5,
        fontweight="bold",
        color="#a04000",
    )
    ax2.set_xticks(yrs_e)
    ax2.set_xlabel("Fiscal Year")
    ax2.set_ylabel("Cosine Distance (Semantic Drift)")
    ax2.set_title("(b) Unsupervised Semantic Drift Cycle (4,412 Calls)", fontsize=10.8, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_clean_horizon_ab(out_path: Path) -> None:
    """繪製跨期程 (a) 5d vs 20d 報酬消融 與 (b) 5d/10d/20d 時間尺度演化（消除編號跳號與標籤重疊）。"""
    metrics = json.loads(STAGE5_5D_METRICS_JSON.read_text(encoding="utf-8"))
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=180)
    fig.patch.set_facecolor("white")

    # (a) 5d vs 20d Excess Return Ablation (L2-Ridge)
    abls = ["M0_quant_base", "M1_plus_llm", "M2_plus_embed", "M3_full_multimodal"]
    labels = ["M0\nQuant", "M1\n+LLM", "M2\n+Embed", "M3\nFull"]
    ic_5d = [metrics["ablation_5d"][a]["rank_ic"]["mean_ic"] for a in abls]
    ic_20d = [metrics["horizon_ablation_20d"][a]["mean_ic"] for a in abls]
    x = np.arange(len(abls))
    w = 0.35
    b1 = ax1.bar(x - w / 2, ic_5d, width=w, color="#2E86AB", label="5d Horizon (Purge 5d)")
    b2 = ax1.bar(x + w / 2, ic_20d, width=w, color="#1B365D", alpha=0.88, label="20d Horizon (Purge 20d)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 0.002 if h >= 0 else -0.002
            ax1.text(bar.get_x() + bar.get_width() / 2, h + offset, f"{h:+.4f}", ha="center", va=va, fontsize=8.3)
    ax1.axhline(0.0, color="#666666", lw=0.8, ls="--")
    ax1.set_ylim(-0.004, 0.078)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Quarterly Mean RankIC (OOS 2019-2025)", fontsize=9)
    ax1.set_title("(a) Excess Return Ablation: 5d vs. 20d (L2-Ridge)", fontsize=10.8, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.3)
    ax1.grid(axis="y", alpha=0.25)

    # (b) Signal Horizon Dynamics: 5d vs 10d vs 20d (non-overlapping annotations!)
    horizons = ["5d", "10d", "20d"]
    xh = np.arange(3)
    icir_m0 = [metrics["horizon_compare"][h]["M0"]["ret_icir"] for h in horizons]
    icir_m3 = [metrics["horizon_compare"][h]["M3"]["ret_icir"] for h in horizons]
    ax2.plot(xh, icir_m0, marker="o", lw=2.1, color="#556B7D", ls="--", label="Return ICIR: M0 Quant")
    ax2.plot(xh, icir_m3, marker="s", lw=2.5, color="#2E86AB", label="Return ICIR: M3 Multimodal")

    # Separate annotation offsets so 5d and 20d never collide with the right-axis ROC-AUC line
    m0_offsets = [(0, 10), (0, 9), (0, -16)]
    m3_offsets = [(0, 9), (0, 9), (0, 9)]
    for i in range(3):
        ax2.annotate(
            f"{icir_m0[i]:+.3f}",
            (xh[i], icir_m0[i]),
            textcoords="offset points",
            xytext=m0_offsets[i],
            ha="center",
            fontsize=8.3,
            color="#4A5D6E",
            fontweight="bold" if i == 2 else "normal",
        )
        ax2.annotate(
            f"{icir_m3[i]:+.3f}",
            (xh[i], icir_m3[i]),
            textcoords="offset points",
            xytext=m3_offsets[i],
            ha="center",
            fontsize=8.5,
            color="#2E86AB",
            fontweight="bold",
        )
    ax2.set_xlim(-0.35, 2.42)
    ax2.set_ylim(-0.08, 0.58)
    ax2.set_xticks(xh)
    ax2.set_xticklabels(["5d\n(1 Week)", "10d\n(2 Weeks)", "20d\n(1 Month)"], fontsize=9)
    ax2.set_ylabel("Quarterly Return ICIR (Left)", fontsize=9, color="#1B365D")
    ax2.axhline(0.0, color="#999999", lw=0.7, ls=":")
    ax2.grid(alpha=0.25)

    ax2_r = ax2.twinx()
    auc_m3 = [metrics["horizon_compare"][h]["M3"]["vol_auc"] for h in horizons]
    ax2_r.plot(xh, auc_m3, marker="^", lw=2.1, color="#C0392B", label="Vol ROC-AUC: M3 (Right)")
    auc_offsets = [(0, -15), (0, -15), (14, 7)]
    for i in range(3):
        ax2_r.annotate(
            f"{auc_m3[i]:.3f}",
            (xh[i], auc_m3[i]),
            textcoords="offset points",
            xytext=auc_offsets[i],
            ha="center",
            fontsize=8.3,
            color="#C0392B",
            fontweight="bold",
        )
    ax2_r.set_ylim(0.70, 0.90)
    ax2_r.set_ylabel("High-Vol ROC-AUC (Right)", fontsize=9, color="#C0392B")
    ax2.set_title("(b) Signal Horizon Dynamics: 5d vs. 10d vs. 20d", fontsize=10.8, fontweight="bold")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.92, fontsize=8.1)

    plt.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_clean_stat_significance(out_path: Path) -> None:
    """重繪統計顯著性與可解釋性總覽圖，並移除主標題「Stage 6」開發代號。"""
    results = json.loads(STAGE6_STAT_SIG_JSON.read_text(encoding="utf-8"))
    # Temporarily intercept fig.suptitle via matplotlib Figure hook to cleanly strip "Stage 6 "
    orig_suptitle = plt.Figure.suptitle

    def _clean_suptitle(self, t, *args, **kwargs):
        if isinstance(t, str) and t.startswith("Stage 6 "):
            t = t[len("Stage 6 ") :]
        return orig_suptitle(self, t, *args, **kwargs)

    plt.Figure.suptitle = _clean_suptitle
    try:
        sig_mod.plot_stat_significance_summary(results, out_path)
    finally:
        plt.Figure.suptitle = orig_suptitle


def generate_upgraded_v3_treeshap(out_path: Path) -> List[Tuple[str, float]]:
    """嚴格於 2016–2023（含 20 日 Purge Gap）擬合升級版 86 維 V3 波動 LightGBM，於 2024–2025 OOS 計算 TreeSHAP。"""
    full_df = pq.read_table(MODEL_DATASET_PATH).to_pandas()
    prep_mat, qa_mat = wf_mod.load_aligned_embedding_matrices(
        full_df["event_id"].astype(str).tolist(), SECTION_EMBEDDINGS_PATH
    )

    fcols = sv_mod.resolve_20d_sv_features("V3_full_20d_sv", exclude_close_only=False)
    cal_yr = pd.to_datetime(full_df["event_trading_date"]).dt.year
    te_mask = cal_yr >= 2024
    tr_mask = (cal_yr <= 2023) & (full_df["post_20d_date"] < full_df.loc[te_mask, "event_trading_date"].min())
    tr_idx = np.flatnonzero(tr_mask.to_numpy())
    te_idx = np.flatnonzero(te_mask.to_numpy())

    assert len(tr_idx) > 0 and len(te_idx) > 0, "Empty train/test split for V3 TreeSHAP!"
    assert full_df.iloc[tr_idx]["post_20d_date"].max() < full_df.iloc[te_idx]["event_trading_date"].min(), "Purge gap violated!"

    pre = wf_mod.InWindowPreprocessor(use_embed_svd=True)
    X_tr, _ = pre.fit_transform(full_df.iloc[tr_idx][fcols], prep_mat[tr_idx], qa_mat[tr_idx])
    X_te, _ = pre.transform(full_df.iloc[te_idx][fcols], prep_mat[te_idx], qa_mat[te_idx])
    feat_names = pre.feature_names_
    X_te_df = pd.DataFrame(X_te, columns=feat_names)

    y_tr = full_df.iloc[tr_idx]["label_log_rv_20d"].to_numpy(dtype=np.float64)
    model = lgb.LGBMRegressor(**MODEL_CFG.lgb_vol_params)
    model.fit(X_tr, y_tr)

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_te_df)
    mean_abs = np.abs(shap_vals).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    top15 = [(feat_names[i], round(float(mean_abs[i]), 5)) for i in order[:15]]

    plt.figure(figsize=(10.2, 6.2))
    shap.summary_plot(shap_vals, X_te_df, max_display=15, show=False)
    plt.title(
        f"Task B: 20d Post-Event Volatility ({len(feat_names)}-Feature V3 LightGBM TreeSHAP, 2024-2025 OOS)",
        fontsize=10.8,
        fontweight="bold",
        pad=12,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    return top15


def generate_clean_bn_champion(out_path: Path) -> Dict[str, Dict[str, float]]:
    """繪製市場中性冠軍 BN_L1_M2_Embed vs. 純量價基準 BN_L0_M0、防禦版 BN_R4 與第一版失敗組 Orig L3 之雙欄淨值與回撤圖。"""
    panel = bt_mod.load_stage6_oos_panel()
    ohlcv_df = pq.read_table(RAW_MARKET_OHLCV_PATH).to_pandas()
    macro_df = pq.read_table(RAW_MACRO_INDEX_PATH).to_pandas()
    stock_ret_mat, spx_ret_series = bt_mod.build_daily_return_panels(ohlcv_df, macro_df)

    target_specs = [
        bt_mod.StrategySpec(
            name="BN_L1_M2_Embed",
            ret_col="pred_ret20_M2_plus_embed_ridge",
            vol20_col="p20vol_V3_full_20d_sv_ridge_cv",
            vol5_col="p5vol_S3_full_5d_ens_vol",
            hedge_mode="beta",
        ),
        bt_mod.StrategySpec(
            name="BN_L0_M0_Quant",
            ret_col="pred_ret20_M0_quant_base_ridge",
            vol20_col="p20vol_V0_quant_20d_sv_ridge_cv",
            vol5_col="p5vol_S0_quant_5d_ridge_cv",
            hedge_mode="beta",
        ),
        bt_mod.StrategySpec(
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
        bt_mod.StrategySpec(
            name="L3_Full_3Engine",
            ret_col="pred_ret20_M3_full_multimodal_ridge",
            vol20_col="p20vol_V3_full_20d_sv_ridge_cv",
            vol5_col="p5vol_S3_full_5d_ens_vol",
            use_risk_adj_rank=True,
            use_inv_vol_sizing=True,
            use_5d_shock_veto=True,
            use_semantic_veto=True,
            use_vol_targeting=True,
        ),
    ]

    curves: Dict[str, pd.DataFrame] = {}
    stats: Dict[str, Dict[str, float]] = {}
    for sp in target_specs:
        sdf = bt_mod.assign_three_engine_signals(panel, sp)
        df_eq, st = bt_mod.simulate_stage6_backtest(
            sdf,
            stock_ret_mat,
            spx_ret_series,
            mode="portable_alpha",
            hedge_mode=sp.hedge_mode,
            use_vol_targeting=sp.use_vol_targeting,
        )
        curves[sp.name] = df_eq
        stats[sp.name] = st

    # 防禦性檢核：與已輸出之冠軍日頻 CSV 完全一致
    ref_bn = pd.read_csv(STAGE6_CHAMPION_BN_DAILY_CSV)
    max_diff = float(np.max(np.abs(curves["BN_L1_M2_Embed"]["net_equity"].to_numpy() - ref_bn["net_equity"].to_numpy())))
    assert max_diff < 1e-6, f"BN_L1_M2_Embed equity mismatch vs CSV: {max_diff}"

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 4.9), dpi=180)
    fig.patch.set_facecolor("white")

    dt = pd.to_datetime(curves["BN_L1_M2_Embed"]["date"])
    post_cutoff_start = pd.Timestamp("2025-01-01")
    dt_end = dt.iloc[-1]

    plot_items = [
        ("BN_L1_M2_Embed", "#1B4F72", "-", 2.6, "BN_L1_M2 Champion"),
        ("BN_L0_M0_Quant", "#7F8C8D", "--", 1.6, "BN_L0_M0 Quant Baseline"),
        ("BN_R4_M2_FullRevised", "#1E8449", "-", 1.8, "BN_R4_M2 Defensive"),
        ("L3_Full_3Engine", "#C0392B", "--", 1.7, "Orig L3: Hard Veto + 1x SPY"),
    ]

    ax1.axhline(1.0, color="#555555", ls=":", lw=0.9)
    ax1.axvspan(post_cutoff_start, dt_end, color="#F39C12", alpha=0.10, zorder=0)
    for k, col, ls, lw, lbl in plot_items:
        d = curves[k]
        st = stats[k]
        cum_pct = (float(d["net_equity"].iloc[-1]) - 1.0) * 100.0
        ax1.plot(
            dt,
            d["net_equity"],
            color=col,
            ls=ls,
            lw=lw,
            label=f"{lbl} (SR={st['net_sharpe']:.2f}, Ret={cum_pct:+.1f}%, MDD={st['net_mdd']*100:.1f}%)",
        )
    ax1.set_ylim(0.89, 1.73)
    ax1.text(
        pd.Timestamp("2025-03-25"),
        0.91,
        "2025\nPost-Cutoff",
        ha="center",
        va="bottom",
        fontsize=6.8,
        fontweight="bold",
        color="#B7791F",
    )
    ax1.set_ylabel("Net Equity (10+2 bps Cost, Start = 1.0)", fontsize=8.6)
    ax1.set_title("(a) Market-Neutral Equity: BN_L1_M2 Champion vs. Baselines", fontsize=10.2, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.3)
    ax1.grid(alpha=0.25)

    ax2.axhline(0.0, color="#555555", ls=":", lw=0.9)
    ax2.axvspan(post_cutoff_start, dt_end, color="#F39C12", alpha=0.10, zorder=0)
    for k, col, ls, lw, lbl in plot_items:
        d = curves[k]
        st = stats[k]
        dd = (d["net_equity"] / d["net_equity"].cummax() - 1.0) * 100.0
        ax2.plot(dt, dd, color=col, ls=ls, lw=lw, label=f"{lbl} (MDD={st['net_mdd']*100:.1f}%)")
        if k == "BN_L1_M2_Embed":
            ax2.fill_between(dt, dd, 0.0, color=col, alpha=0.10)
    ax2.set_ylabel("Underwater Drawdown (%)", fontsize=8.6)
    ax2.set_title("(b) Market-Neutral Underwater Drawdown Comparison", fontsize=10.2, fontweight="bold")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.5)
    ax2.grid(alpha=0.25)

    plt.tight_layout(pad=1.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {
        k: {
            "net_sharpe": round(float(v["net_sharpe"]), 3),
            "net_cum_ret_pct": round(float(curves[k]["net_equity"].iloc[-1] - 1.0) * 100.0, 2),
            "net_mdd_pct": round(float(v["net_mdd"]) * 100.0, 2),
        }
        for k, v in stats.items()
    }


def main() -> None:
    ensure_project_dirs()
    REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    p_macro = REPORT_FIG_DIR / "fig_macro_cycle.png"
    p_horizon = REPORT_FIG_DIR / "fig_horizon_ab.png"
    p_stat = REPORT_FIG_DIR / "fig_stat_significance.png"
    p_shap = REPORT_FIG_DIR / "fig_treeshap_v3_vol.png"
    p_bn = REPORT_FIG_DIR / "fig_bn_champion_vs_baselines.png"

    generate_clean_macro_cycle(p_macro)
    print(f"[OK] {p_macro}")

    generate_clean_horizon_ab(p_horizon)
    print(f"[OK] {p_horizon}")

    generate_clean_stat_significance(p_stat)
    print(f"[OK] {p_stat}")

    top15 = generate_upgraded_v3_treeshap(p_shap)
    print(f"[OK] {p_shap}")
    print("[V3 86-Feature 20d Vol TreeSHAP Top 15]:")
    for rank, (fname, val) in enumerate(top15, 1):
        print(f"  {rank:2d}. {fname:<28s} mean|SHAP|={val:.5f}")

    bn_summary = generate_clean_bn_champion(p_bn)
    print(f"[OK] {p_bn}")
    print("[BN Champion vs. Baselines]:", bn_summary)


if __name__ == "__main__":
    main()
