"""產生 Stage 6 回測專題報告之補充視覺化圖表（全從 stage6_backtest_metrics.json 讀取，零硬編碼）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import STAGE5_FIGURES_DIR, STAGE6_METRICS_JSON, ensure_project_dirs


def _load_metrics(path: Path = STAGE6_METRICS_JSON) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_efficiency_frontier_and_marginals(m: Dict[str, Any], out_path: Path) -> None:
    """圖 1：(a) 全策略扣費後風險-報酬效率前緣；(b) 各關鍵方法論元件對扣費後 Sharpe 之邊際貢獻。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    # (a) Risk-Return Efficiency Frontier
    pa = m["portable_alpha_levels"]
    pm = m["portable_alpha_marginal"]
    bn = m["revised_beta_neutral"]
    lo = m["long_only_levels"]
    lor = m["long_only_revised"]
    spx = m["spx_benchmark"]

    # Iso-Sharpe rays
    xv = np.linspace(0.0, 22.5, 200)
    for sr_lvl, ls_col in ((0.5, "#BDC3C7"), (0.8, "#95A5A6"), (1.0, "#5D6D7E"), (1.2, "#1E8449")):
        yv = sr_lvl * xv
        mask = yv <= 18.5
        ax1.plot(xv[mask], yv[mask], ls="--", lw=0.95, color=ls_col, alpha=0.65)
        if mask.any():
            lx = xv[mask][-1]
            ly = yv[mask][-1]
            ax1.text(lx - 0.25, ly - 0.35, f"SR={sr_lvl:.1f}", fontsize=7.4, color=ls_col, ha="right", fontweight="bold")

    points: List[Tuple[str, float, float, float, str, str, Tuple[int, int]]] = [
        ("Orig L0", pa["L0_M0_Quant"]["net_ann_vol"] * 100, pa["L0_M0_Quant"]["net_ann_ret"] * 100, pa["L0_M0_Quant"]["net_sharpe"], "#7F8C8D", "o", (9, -8)),
        ("Orig L1b M2", pm["L1b_M2_Embed"]["net_ann_vol"] * 100, pm["L1b_M2_Embed"]["net_ann_ret"] * 100, pm["L1b_M2_Embed"]["net_sharpe"], "#2E86AB", "o", (14, -1)),
        ("Orig L3 Hard", pa["L3_Full_3Engine"]["net_ann_vol"] * 100, pa["L3_Full_3Engine"]["net_ann_ret"] * 100, pa["L3_Full_3Engine"]["net_sharpe"], "#C0392B", "X", (8, 3)),
        ("BN-L0 M0", bn["BN_L0_M0_Quant"]["net_ann_vol"] * 100, bn["BN_L0_M0_Quant"]["net_ann_ret"] * 100, bn["BN_L0_M0_Quant"]["net_sharpe"], "#566573", "s", (10, 7)),
        ("BN-L1 M2\n(PA Best)", bn["BN_L1_M2_Embed"]["net_ann_vol"] * 100, bn["BN_L1_M2_Embed"]["net_ann_ret"] * 100, bn["BN_L1_M2_Embed"]["net_sharpe"], "#1B4F72", "D", (-58, 12)),
        ("BN-R2 Soft", bn["BN_R2_M2_SoftDual"]["net_ann_vol"] * 100, bn["BN_R2_M2_SoftDual"]["net_ann_ret"] * 100, bn["BN_R2_M2_SoftDual"]["net_sharpe"], "#2874A6", "s", (-46, -15)),
        ("BN-R4 Full", bn["BN_R4_M2_FullRevised"]["net_ann_vol"] * 100, bn["BN_R4_M2_FullRevised"]["net_ann_ret"] * 100, bn["BN_R4_M2_FullRevised"]["net_sharpe"], "#148F77", "s", (8, -4)),
        ("LO L0 M0", lo["L0_M0_Quant"]["net_ann_vol"] * 100, lo["L0_M0_Quant"]["net_ann_ret"] * 100, lo["L0_M0_Quant"]["net_sharpe"], "#7F8C8D", "^", (-50, -14)),
        ("LO L3 Hard", lo["L3_Full_3Engine"]["net_ann_vol"] * 100, lo["L3_Full_3Engine"]["net_ann_ret"] * 100, lo["L3_Full_3Engine"]["net_sharpe"], "#C0392B", "^", (8, 2)),
        ("LO-L1 M2", lor["LO_L1_M2_Embed"]["net_ann_vol"] * 100, lor["LO_L1_M2_Embed"]["net_ann_ret"] * 100, lor["LO_L1_M2_Embed"]["net_sharpe"], "#2E86AB", "^", (-20, 9)),
        ("LO-R4 M2\n(Overall Best)", lor["LO_R4_M2_FullRevised"]["net_ann_vol"] * 100, lor["LO_R4_M2_FullRevised"]["net_ann_ret"] * 100, lor["LO_R4_M2_FullRevised"]["net_sharpe"], "#1E8449", "*", (10, -8)),
        ("S&P 500\nBuy&Hold", spx["ann_vol"] * 100, spx["ann_return"] * 100, spx["sharpe"], "#2C3E50", "P", (-45, -24)),
    ]

    for lbl, vx, ry, sr, col, mk, offset in points:
        sz = 190 if mk == "*" else (115 if mk in ("D", "P") else 78)
        ax1.scatter(vx, ry, s=sz, c=col, marker=mk, edgecolors="white", linewidths=0.9, zorder=5)
        ax1.annotate(
            f"{lbl} ({sr:.2f})",
            (vx, ry),
            textcoords="offset points",
            xytext=offset,
            fontsize=7.1,
            fontweight="bold" if mk in ("*", "D", "P") else "normal",
            color=col,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.80),
        )

    ax1.set_xlim(3.5, 22.5)
    ax1.set_ylim(-0.8, 18.5)
    ax1.set_xlabel("Annualized Net Volatility (%)", fontsize=8.8)
    ax1.set_ylabel("Annualized Net Return (%)", fontsize=8.8)
    ax1.set_title("(a) Net Risk-Return Efficiency Frontier (All Strategies vs. S&P 500)", fontsize=10.0, fontweight="bold")
    ax1.grid(alpha=0.25)

    # (b) Marginal Contribution of Each Methodological Component (Delta Net Sharpe)
    deltas = [
        ("LO: +Soft 5d/20d +Sem +VolTgt\n(LO-R4 vs LO-L1 M2)", lor["LO_R4_M2_FullRevised"]["net_sharpe"] - lor["LO_L1_M2_Embed"]["net_sharpe"]),
        ("PA: Beta-Neutral on Orig L3\n(Beta Hedge vs 1.0x SPY)", m["beta_hedge_l3"]["net_sharpe"] - pa["L3_Full_3Engine"]["net_sharpe"]),
        ("PA: +20d Embedding (M2 vs M0)\n(BN-L1 M2 vs BN-L0 M0)", bn["BN_L1_M2_Embed"]["net_sharpe"] - bn["BN_L0_M0_Quant"]["net_sharpe"]),
        ("PA: Beta-Neutral on M0 Quant\n(BN-L0 vs Orig L0)", bn["BN_L0_M0_Quant"]["net_sharpe"] - pa["L0_M0_Quant"]["net_sharpe"]),
        ("PA: Beta-Neutral on M2 Embed\n(BN-L1 vs Orig L1b)", bn["BN_L1_M2_Embed"]["net_sharpe"] - pm["L1b_M2_Embed"]["net_sharpe"]),
        ("PA: Uncond. 5d Soft Scaling\n(BN-R1 vs BN-L1 M2)", bn["BN_R1_M2_Soft5d"]["net_sharpe"] - bn["BN_L1_M2_Embed"]["net_sharpe"]),
        ("Orig PA: Risk-Adj Rank (r/vol)\n(L2a vs Orig L1 M3)", pm["L2a_Only_RiskAdjRank"]["net_sharpe"] - pa["L1_M3_Multimodal"]["net_sharpe"]),
        ("Orig PA: Hard 5d+Sem Vetoes\n(L3c vs L2)", pm["L3c_BothVetoes_NoVolTgt"]["net_sharpe"] - pa["L2_Plus_20d_V3"]["net_sharpe"]),
    ]

    labels = [d[0] for d in deltas][::-1]
    vals = [d[1] for d in deltas][::-1]
    colors = ["#1E8449" if v >= 0 else "#C0392B" for v in vals]
    y = np.arange(len(labels))
    ax2.barh(y, vals, color=colors, height=0.62, alpha=0.88)
    ax2.axvline(0.0, color="#333333", lw=0.9)
    for yi, v in zip(y, vals):
        ha = "left" if v >= 0 else "right"
        pad = 0.012 if v >= 0 else -0.012
        ax2.text(v + pad, yi, f"{v:+.3f}", va="center", ha=ha, fontsize=7.7, fontweight="bold", color="#1E8449" if v >= 0 else "#922B21")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.set_xlim(-0.32, 0.38)
    ax2.set_xlabel("Marginal Change in Net Sharpe Ratio (10+2 bps / 10 bps)", fontsize=8.8)
    ax2.set_title("(b) Isolated Marginal Contribution of Each Engine & Design Choice", fontsize=10.0, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)

    plt.tight_layout(pad=1.4)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_vix_cost_and_beta_diagnostics(m: Dict[str, Any], out_path: Path) -> None:
    """圖 4：(a) VIX 狀態高波動報酬機制；(b) 交易成本敏感度；(c) 實際組合對 S&P 500 Beta 稽核。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), dpi=180)
    fig.patch.set_facecolor("white")

    # (a) VIX Regime Breakdown (BN_R2_M2_SoftDual)
    ax = axes[0]
    vix_rows = m["vix_regime_bn_r2"]
    regimes = ["Low VIX\n(<18)", "Normal VIX\n(18-25)", "High VIX\n(>=25)"]
    all_ret = [r["mean_trade_net_ret"] * 100.0 for r in vix_rows]
    soft_ret = [r["soft_scaled_mean_net_ret"] * 100.0 for r in vix_rows]
    x = np.arange(len(regimes))
    ax.bar(x - 0.19, all_ret, width=0.36, color="#1B4F72", label="All Top-20% Trades")
    ax.bar(x + 0.19, soft_ret, width=0.36, color="#E67E22", label="High-Vol Soft-Scaled Subset")
    for i in range(len(regimes)):
        ax.text(x[i] - 0.19, all_ret[i] + 0.03, f"+{all_ret[i]:.2f}%", ha="center", fontsize=7.4, fontweight="bold", color="#1B4F72")
        ax.text(x[i] + 0.19, soft_ret[i] + 0.03, f"+{soft_ret[i]:.2f}%", ha="center", fontsize=7.4, fontweight="bold", color="#B9770E")
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=8.1)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Mean 20d Beta-Neutral Net Return (%)", fontsize=8.4)
    ax.set_title("(a) VIX Regime: High-Vol = Alpha vs. Tail Risk", fontsize=9.4, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)
    ax.grid(axis="y", alpha=0.25)

    # (b) Cost Sensitivity Across Slippage Scenarios
    ax = axes[1]
    cost_keys = ["0bps_gross", "10_plus_2bps_primary", "10_plus_10bps_symmetric", "20_plus_2bps_high_slip"]
    cost_lbls = ["0 bps\n(Gross)", "10+2 bps\n(Primary)", "10+10 bps\n(Symm.)", "20+2 bps\n(2x Slip)"]
    xc = np.arange(len(cost_keys))
    sr_l3 = [m["cost_sensitivity_l3"][k]["net_sharpe"] for k in cost_keys]
    sr_r2 = [m["cost_sensitivity_bn_r2"][k]["net_sharpe"] for k in cost_keys]
    sr_r4 = [m["cost_sensitivity_bn_r4"][k]["net_sharpe"] for k in cost_keys]
    ax.plot(xc, sr_r2, "s-", color="#1B4F72", lw=2.2, label="Rev BN-R2 (M2 SoftDual)")
    ax.plot(xc, sr_r4, "^-", color="#1E8449", lw=2.1, label="Rev BN-R4 (Full Revised)")
    ax.plot(xc, sr_l3, "o--", color="#C0392B", lw=1.9, label="Orig L3 (Hard Veto)")
    for i in range(len(cost_keys)):
        ax.annotate(f"{sr_r2[i]:.2f}", (xc[i], sr_r2[i]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.3, fontweight="bold", color="#1B4F72")
        ax.annotate(f"{sr_r4[i]:.2f}", (xc[i], sr_r4[i]), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.1, color="#1E8449")
        ax.annotate(f"{sr_l3[i]:.2f}", (xc[i], sr_l3[i]), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.1, color="#C0392B")
    ax.axhline(0.0, color="#444444", lw=0.8, ls=":")
    ax.set_xticks(xc)
    ax.set_xticklabels(cost_lbls, fontsize=7.8)
    ax.set_ylim(-0.35, 1.25)
    ax.set_ylabel("Net Sharpe Ratio", fontsize=8.4)
    ax.set_title("(b) Transaction Cost & Slippage Stress Test", fontsize=9.4, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.1)
    ax.grid(alpha=0.25)

    # (c) Realized Portfolio Beta vs S&P 500 Audit
    ax = axes[2]
    pa = m["portable_alpha_levels"]
    pm = m["portable_alpha_marginal"]
    bn = m["revised_beta_neutral"]
    beta_items = [
        ("Orig L0 (1x SPY)", pa["L0_M0_Quant"]["beta_vs_spx"]),
        ("Orig L1b M2 (1x SPY)", pm["L1b_M2_Embed"]["beta_vs_spx"]),
        ("Orig L2 V3 (1x SPY)", pa["L2_Plus_20d_V3"]["beta_vs_spx"]),
        ("Orig L3a 5dVeto", pm["L3a_Plus_5dShockVeto"]["beta_vs_spx"]),
        ("Orig L3 Hard", pa["L3_Full_3Engine"]["beta_vs_spx"]),
        ("Rev BN-L0 M0", bn["BN_L0_M0_Quant"]["beta_vs_spx"]),
        ("Rev BN-L1 M2", bn["BN_L1_M2_Embed"]["beta_vs_spx"]),
        ("Rev BN-R2 Soft", bn["BN_R2_M2_SoftDual"]["beta_vs_spx"]),
        ("Rev BN-R4 Full", bn["BN_R4_M2_FullRevised"]["beta_vs_spx"]),
    ][::-1]
    yb = np.arange(len(beta_items))
    bvals = [b[1] for b in beta_items]
    bcols = ["#1E8449" if "Rev" in b[0] else "#C0392B" for b in beta_items]
    ax.barh(yb, bvals, color=bcols, height=0.62, alpha=0.85)
    ax.axvline(0.0, color="#222222", lw=0.9)
    ax.axvspan(-0.035, 0.035, color="#D5F5E3", alpha=0.45, zorder=0)
    for yi, bv in zip(yb, bvals):
        ha = "left" if bv >= 0 else "right"
        pad = 0.004 if bv >= 0 else -0.004
        ax.text(bv + pad, yi, f"{bv:+.3f}", va="center", ha=ha, fontsize=7.2, fontweight="bold", color="#1E8449" if bv >= 0 else "#922B21")
    ax.set_yticks(yb)
    ax.set_yticklabels([b[0] for b in beta_items], fontsize=7.4)
    ax.set_xlim(-0.165, 0.065)
    ax.set_xlabel("Realized OOS Beta vs. S&P 500", fontsize=8.4)
    ax.set_title("(c) Market Neutrality Audit (1x SPY vs. Beta-N)", fontsize=9.4, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout(pad=1.3)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_project_dirs()
    m = _load_metrics()
    f1 = STAGE5_FIGURES_DIR / "fig_s6rep_1_all_strategies_frontier.png"
    f4 = STAGE5_FIGURES_DIR / "fig_s6rep_4_vix_cost_and_beta.png"
    plot_efficiency_frontier_and_marginals(m, f1)
    plot_vix_cost_and_beta_diagnostics(m, f4)
    print(f"[Stage 6 Report Figures] 已產出：{f1.name}, {f4.name}")


if __name__ == "__main__":
    main()
