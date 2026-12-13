"""產出 Stage 3 個股盲測雙案例圖（QCOM 2024-02-01 看多命中 vs. UNH 2025-04-17 Post-Cutoff 避雷攔截）。

嚴格遵守 AGENTS.md：
1. 所有資料路徑自 src/config.py 統一讀取，零硬編碼。
2. 直接自 data/01_raw/market_ohlcv_raw.parquet、macro_index_raw.parquet 與 data/04_features/model_dataset.parquet
   計算真實日線路徑與近 5 季語義軌跡，並做 Fail-Fast 數值核對（assert 與標籤一致）。
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

from src.config import (
    MODEL_DATASET_PATH,
    OOS_PREDICTIONS_PATH,
    PROJECT_ROOT,
    RAW_MACRO_INDEX_PATH,
    RAW_MARKET_OHLCV_PATH,
    STAGE5_FIGURES_DIR,
)

OUTPUT_PNG_PATH: Path = STAGE5_FIGURES_DIR / "fig_stage3_stock_cases.png"
PPT_IMAGES_DIR: Path = (
    PROJECT_ROOT
    / "projects"
    / "fintech_group7_presentation_ppt169_20261208"
    / "images"
)

# 專案統一期刊色系（對齊 spec_lock.md）
COLORS: Dict[str, str] = {
    "navy": "#122E52",
    "teal": "#12706C",
    "green": "#1C7648",
    "green_light": "#EBF7F0",
    "red": "#AA2424",
    "red_light": "#FDEEEE",
    "amber": "#B06E10",
    "gray": "#64748B",
    "bar_muted": "#CBD5E1",
    "grid": "#E4EAF2",
    "pre_bg": "#F5F8FC",
    "text": "#1B2430",
    "subtext": "#5F6978",
}


def load_event_series(
    symbol: str,
    event_id: str,
    ds: pd.DataFrame,
    mkt: pd.DataFrame,
    spx: pd.DataFrame,
    pre_days: int = 5,
    post_days: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """萃取單一個股事件之 [-pre_days, +post_days] 累計報酬路徑與近 5 季語義序列。"""
    sub = ds[ds["symbol"] == symbol].sort_values("event_trading_date").reset_index(drop=True)
    matches = sub.index[sub["event_id"] == event_id]
    if len(matches) != 1:
        raise ValueError(f"無法唯一匹配事件：{event_id}")
    idx = int(matches[0])
    ev_row = sub.iloc[idx]
    q_hist = sub.iloc[max(0, idx - 4) : idx + 1].copy().reset_index(drop=True)

    ev_date = pd.to_datetime(ev_row["event_trading_date"])
    s_px = mkt[mkt["symbol"] == symbol].copy()
    s_px["date"] = pd.to_datetime(s_px["date"])
    s_px = s_px.sort_values("date").reset_index(drop=True)

    t0_matches = s_px.index[s_px["date"] == ev_date]
    if len(t0_matches) != 1:
        raise ValueError(f"{symbol} 缺少事件日 {ev_date.date()} 行情。")
    t0_i = int(t0_matches[0])

    win = s_px.iloc[t0_i - pre_days : t0_i + post_days + 1][["date", "close"]].copy()
    win = win.rename(columns={"close": "stock_close"}).reset_index(drop=True)
    win["rel_day"] = np.arange(-pre_days, post_days + 1)

    spx_df = spx[["date", "close"]].copy()
    spx_df["date"] = pd.to_datetime(spx_df["date"])
    spx_df = spx_df.rename(columns={"close": "spx_close"})
    win = win.merge(spx_df, on="date", how="left")
    if win["spx_close"].isna().any():
        raise ValueError(f"{event_id} 視窗內存在缺漏 S&P 500 交易日！")

    p0_stk = float(win.loc[win["rel_day"] == 0, "stock_close"].iloc[0])
    p0_spx = float(win.loc[win["rel_day"] == 0, "spx_close"].iloc[0])
    win["stk_cum_pct"] = (win["stock_close"] / p0_stk - 1.0) * 100.0
    win["spx_cum_pct"] = (win["spx_close"] / p0_spx - 1.0) * 100.0

    # Fail-Fast 核對：20d 報酬須與主特徵表一致（誤差 < 0.05%）
    calc_stk_20 = float(win.loc[win["rel_day"] == post_days, "stk_cum_pct"].iloc[0])
    calc_spx_20 = float(win.loc[win["rel_day"] == post_days, "spx_cum_pct"].iloc[0])
    lbl_stk_20 = float(ev_row["label_ret_20d"]) * 100.0
    lbl_spx_20 = float(ev_row["label_spx_ret_20d"]) * 100.0
    assert abs(calc_stk_20 - lbl_stk_20) < 0.05, f"{event_id} 股價 20d 不一致: {calc_stk_20} vs {lbl_stk_20}"
    assert abs(calc_spx_20 - lbl_spx_20) < 0.05, f"{event_id} 大盤 20d 不一致: {calc_spx_20} vs {lbl_spx_20}"

    return win, q_hist, ev_row


def format_q_label(event_id: str, is_current: bool) -> str:
    """將 QCOM_2024_Q1 轉為精簡標籤 24Q1（當季加 t=0 標記）。"""
    parts = event_id.split("_")
    short = f"{parts[1][-2:]}{parts[2]}"
    return f"{short}\n(t=0)" if is_current else short


def plot_stock_cases() -> Path:
    """繪製左右雙案例（QCOM 看多命中 + UNH 避雷攔截）高解析度期刊圖表。"""
    ds = pd.read_parquet(MODEL_DATASET_PATH)
    oos = pd.read_parquet(OOS_PREDICTIONS_PATH)
    mkt = pd.read_parquet(RAW_MARKET_OHLCV_PATH)
    mac = pd.read_parquet(RAW_MACRO_INDEX_PATH)
    spx = mac[mac["symbol"] == "^GSPC"].copy()

    ds = ds.merge(
        oos[
            [
                "event_id",
                "pred_ret20_M0_quant_base_ridge",
                "pred_ret20_M2_plus_embed_ridge",
            ]
        ],
        on="event_id",
        how="left",
    )

    qcom_win, qcom_q, qcom_ev = load_event_series("QCOM", "QCOM_2024_Q1", ds, mkt, spx)
    unh_win, unh_q, unh_ev = load_event_series("UNH", "UNH_2025_Q1", ds, mkt, spx)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": COLORS["text"],
            "ytick.color": COLORS["text"],
        }
    )

    fig = plt.figure(figsize=(13.6, 5.15), dpi=200, facecolor="#FFFFFF")
    gs = gridspec.GridSpec(
        2,
        2,
        height_ratios=[2.35, 1.05],
        width_ratios=[1.0, 1.0],
        left=0.055,
        right=0.945,
        top=0.915,
        bottom=0.095,
        wspace=0.20,
        hspace=0.42,
    )

    # ==================== LEFT TOP: QCOM Event-Study Return Path ====================
    ax_lt = fig.add_subplot(gs[0, 0])
    x = qcom_win["rel_day"].to_numpy()
    y_stk = qcom_win["stk_cum_pct"].to_numpy()
    y_spx = qcom_win["spx_cum_pct"].to_numpy()

    ax_lt.axvspan(-5, 0, color=COLORS["pre_bg"], alpha=0.9, zorder=0)
    ax_lt.axhline(0, color="#CBD5E1", lw=1.0, zorder=1)
    ax_lt.axvline(0, color=COLORS["navy"], lw=1.35, ls="--", zorder=2)

    mask_post = x >= 0
    ax_lt.fill_between(
        x[mask_post],
        y_spx[mask_post],
        y_stk[mask_post],
        color=COLORS["green"],
        alpha=0.14,
        zorder=2,
    )
    ax_lt.plot(x, y_spx, color=COLORS["gray"], lw=1.9, ls="--", label="S&P 500 (+4.7%)", zorder=3)
    ax_lt.plot(x, y_stk, color=COLORS["green"], lw=2.8, label="QCOM (+16.2%)", zorder=4)
    ax_lt.scatter([0, 20], [0.0, y_stk[-1]], color=COLORS["green"], s=36, zorder=5)
    ax_lt.scatter([20], [y_spx[-1]], color=COLORS["gray"], s=28, zorder=5)

    ax_lt.set_title(
        "Case A (Bullish Alpha): QCOM (2024-02-01) — Smooth Drift, +11.5% Excess",
        fontsize=11.0,
        fontweight="bold",
        color=COLORS["green"],
        pad=8,
    )
    ax_lt.set_ylabel("Cum. Return vs. t=0 (%)", fontsize=9.2, fontweight="bold", color=COLORS["text"])
    ax_lt.set_xlim(-5.2, 23.6)
    ax_lt.set_ylim(-5.5, 22.5)
    ax_lt.set_xticks([-5, 0, 5, 10, 15, 20])
    ax_lt.set_xticklabels(["t-5", "t=0", "t+5", "t+10", "t+15", "t+20"], fontsize=8.8)
    ax_lt.tick_params(axis="y", labelsize=8.8)
    ax_lt.grid(True, color=COLORS["grid"], lw=0.75, zorder=0)
    ax_lt.spines["top"].set_visible(False)
    ax_lt.spines["right"].set_visible(False)

    # Endpoint labels
    ax_lt.text(20.4, y_stk[-1], "+16.2%", color=COLORS["green"], fontsize=9.3, fontweight="bold", va="center")
    ax_lt.text(20.4, y_spx[-1] - 0.2, "+4.7%", color=COLORS["gray"], fontsize=8.8, fontweight="bold", va="center")

    # Shaded excess badge
    ax_lt.text(
        14.2,
        6.2,
        "Excess Return\n+11.5%",
        color=COLORS["green"],
        fontsize=9.2,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFFFF", edgecolor=COLORS["green"], lw=1.1, alpha=0.95),
        zorder=6,
    )

    # t=0 Signal callout
    ax_lt.annotate(
        "t=0 Signal (No Leakage)\nLLM Opt 68.5 (+11.5 vs 4Q Avg, P98)\nM0 P76 -> M2 P92 (Buy)",
        xy=(0, 0),
        xytext=(-4.6, 12.8),
        fontsize=7.9,
        color=COLORS["navy"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F1FAF5", edgecolor=COLORS["teal"], lw=1.0),
        arrowprops=dict(arrowstyle="->", color=COLORS["navy"], lw=1.1, connectionstyle="arc3,rad=0.12"),
        zorder=7,
    )
    ax_lt.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=COLORS["grid"], fontsize=8.3)

    # ==================== LEFT BOTTOM: QCOM 5-Quarter Semantic History ====================
    ax_lb = fig.add_subplot(gs[1, 0])
    qx = np.arange(len(qcom_q))
    q_labels = [format_q_label(eid, i == len(qcom_q) - 1) for i, eid in enumerate(qcom_q["event_id"])]
    bar_colors = [COLORS["bar_muted"]] * (len(qcom_q) - 1) + [COLORS["green"]]
    bar_colors[1] = "#94A3B8"  # 23Q2 trough slightly darker muted gray

    bars = ax_lb.bar(qx, qcom_q["optimism_score"], width=0.46, color=bar_colors, edgecolor="#FFFFFF", lw=0.6, zorder=2)
    for i, b in enumerate(bars):
        val = float(qcom_q["optimism_score"].iloc[i])
        if i == len(qcom_q) - 1:
            ax_lb.text(
                b.get_x() + b.get_width() / 2,
                val - 12.0,
                f"{val:.1f}",
                ha="center",
                va="top",
                fontsize=8.3,
                fontweight="bold",
                color="#FFFFFF",
                zorder=5,
            )
        else:
            ax_lb.text(
                b.get_x() + b.get_width() / 2,
                val + 2.5,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if i == 1 else "normal",
                color=COLORS["subtext"],
            )

    ax_lb.set_ylim(0, 106)
    ax_lb.set_yticks([0, 40, 80])
    ax_lb.set_ylabel("LLM Opt.", fontsize=8.5, fontweight="bold", color=COLORS["navy"])
    ax_lb.set_xticks(qx)
    ax_lb.set_xticklabels(q_labels, fontsize=8.2)
    ax_lb.tick_params(axis="y", labelsize=8.0)
    ax_lb.grid(axis="y", color=COLORS["grid"], lw=0.7, zorder=0)
    ax_lb.spines["top"].set_visible(False)

    ax_lb2 = ax_lb.twinx()
    ax_lb2.plot(
        qx,
        qcom_q["qoq_full_drift"],
        color=COLORS["teal"],
        lw=2.1,
        marker="o",
        markersize=5.2,
        label="QoQ Embed Drift",
        zorder=4,
    )
    ax_lb2.set_ylim(0.0, 0.078)
    ax_lb2.set_yticks([0.02, 0.04, 0.06])
    ax_lb2.set_ylabel("Embed Drift", fontsize=8.3, fontweight="bold", color=COLORS["teal"])
    ax_lb2.tick_params(axis="y", labelsize=8.0, colors=COLORS["teal"])
    ax_lb2.spines["top"].set_visible(False)

    ax_lb.set_title(
        "5-Quarter Semantic Shift: Opt +11.5 vs 4Q Avg (P98) & Stable Drift (0.024)",
        fontsize=8.6,
        fontweight="bold",
        color=COLORS["navy"],
        pad=5,
    )
    ax_lb2.annotate(
        "Stable Drift (0.024)",
        xy=(4, float(qcom_q["qoq_full_drift"].iloc[-1])),
        xytext=(2.55, 0.067),
        fontsize=7.9,
        fontweight="bold",
        color=COLORS["teal"],
        arrowprops=dict(arrowstyle="->", color=COLORS["teal"], lw=1.0),
    )

    # ==================== RIGHT TOP: UNH Event-Study Return Path ====================
    ax_rt = fig.add_subplot(gs[0, 1])
    ux = unh_win["rel_day"].to_numpy()
    uy_stk = unh_win["stk_cum_pct"].to_numpy()
    uy_spx = unh_win["spx_cum_pct"].to_numpy()

    ax_rt.axvspan(-5, 0, color=COLORS["pre_bg"], alpha=0.9, zorder=0)
    ax_rt.axhline(0, color="#CBD5E1", lw=1.0, zorder=1)
    ax_rt.axvline(0, color=COLORS["navy"], lw=1.35, ls="--", zorder=2)

    u_post = ux >= 0
    ax_rt.fill_between(
        ux[u_post],
        uy_spx[u_post],
        uy_stk[u_post],
        color=COLORS["red"],
        alpha=0.13,
        zorder=2,
    )
    ax_rt.plot(ux, uy_spx, color=COLORS["gray"], lw=1.9, ls="--", label="S&P 500 (+12.8%)", zorder=3)
    ax_rt.plot(ux, uy_stk, color=COLORS["red"], lw=2.8, label="UNH (-35.7%)", zorder=4)
    ax_rt.scatter([0, 20], [0.0, uy_stk[-1]], color=COLORS["red"], s=36, zorder=5)
    ax_rt.scatter([20], [uy_spx[-1]], color=COLORS["gray"], s=28, zorder=5)

    ax_rt.set_title(
        "Case B (Crash Veto): UNH (2025-04-17, Post-Cutoff) — -48.5% Excess",
        fontsize=11.0,
        fontweight="bold",
        color=COLORS["red"],
        pad=8,
    )
    ax_rt.set_ylabel("Cum. Return vs. t=0 (%)", fontsize=9.2, fontweight="bold", color=COLORS["text"])
    ax_rt.set_xlim(-5.2, 23.9)
    ax_rt.set_ylim(-48.0, 42.0)
    ax_rt.set_xticks([-5, 0, 5, 10, 15, 20])
    ax_rt.set_xticklabels(["t-5", "t=0", "t+5", "t+10", "t+15", "t+20"], fontsize=8.8)
    ax_rt.tick_params(axis="y", labelsize=8.8)
    ax_rt.grid(True, color=COLORS["grid"], lw=0.75, zorder=0)
    ax_rt.spines["top"].set_visible(False)
    ax_rt.spines["right"].set_visible(False)

    ax_rt.text(20.4, uy_spx[-1], "+12.8%", color=COLORS["gray"], fontsize=8.8, fontweight="bold", va="center")
    ax_rt.text(20.4, uy_stk[-1], "-35.7%", color=COLORS["red"], fontsize=9.3, fontweight="bold", va="center")

    ax_rt.text(
        15.6,
        -2.5,
        "Excess Return\n-48.5%",
        color=COLORS["red"],
        fontsize=9.2,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFFFF", edgecolor=COLORS["red"], lw=1.1, alpha=0.96),
        zorder=6,
    )

    ax_rt.annotate(
        "t=0 Red Flag (Post-Cutoff)\nLLM Opt -25.0 QoQ (40) | Evas 62\nQuant P86 -> Semantic Veto!",
        xy=(0, 0),
        xytext=(-4.6, -39.5),
        fontsize=8.0,
        color=COLORS["red"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=COLORS["red_light"], edgecolor=COLORS["red"], lw=1.0),
        arrowprops=dict(arrowstyle="->", color=COLORS["red"], lw=1.1, connectionstyle="arc3,rad=-0.12"),
        zorder=7,
    )
    ax_rt.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=COLORS["grid"], fontsize=8.3)

    # ==================== RIGHT BOTTOM: UNH 5-Quarter Semantic History ====================
    ax_rb = fig.add_subplot(gs[1, 1])
    uqx = np.arange(len(unh_q))
    uq_labels = [format_q_label(eid, i == len(unh_q) - 1) for i, eid in enumerate(unh_q["event_id"])]
    u_bar_colors = [COLORS["bar_muted"]] * (len(unh_q) - 1) + [COLORS["red"]]

    ubars = ax_rb.bar(uqx, unh_q["optimism_score"], width=0.46, color=u_bar_colors, edgecolor="#FFFFFF", lw=0.6, zorder=2)
    for i, b in enumerate(ubars):
        val = float(unh_q["optimism_score"].iloc[i])
        if i == len(unh_q) - 1:
            ax_rb.text(
                b.get_x() + b.get_width() / 2,
                val - 9.0,
                f"{val:.0f}",
                ha="center",
                va="top",
                fontsize=8.6,
                fontweight="bold",
                color="#FFFFFF",
                zorder=5,
            )
        else:
            ax_rb.text(
                b.get_x() + b.get_width() / 2,
                val + 2.5,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=COLORS["subtext"],
            )

    ax_rb.set_ylim(0, 98)
    ax_rb.set_yticks([0, 40, 80])
    ax_rb.set_ylabel("LLM Opt.", fontsize=8.5, fontweight="bold", color=COLORS["navy"])
    ax_rb.set_xticks(uqx)
    ax_rb.set_xticklabels(uq_labels, fontsize=8.2)
    ax_rb.tick_params(axis="y", labelsize=8.0)
    ax_rb.grid(axis="y", color=COLORS["grid"], lw=0.7, zorder=0)
    ax_rb.spines["top"].set_visible(False)

    ax_rb2 = ax_rb.twinx()
    ax_rb2.plot(
        uqx,
        unh_q["qa_evasiveness"],
        color=COLORS["amber"],
        lw=2.1,
        marker="^",
        markersize=5.6,
        label="Q&A Evasiveness",
        zorder=4,
    )
    ax_rb2.set_ylim(18, 82)
    ax_rb2.set_yticks([30, 50, 70])
    ax_rb2.set_ylabel("Q&A Evasion", fontsize=8.3, fontweight="bold", color=COLORS["amber"])
    ax_rb2.tick_params(axis="y", labelsize=8.0, colors=COLORS["amber"])
    ax_rb2.spines["top"].set_visible(False)

    ax_rb.set_title(
        "5-Quarter Semantic Cliff: Opt Plunge (-25) & Evasion Surge (34 -> 62)",
        fontsize=8.8,
        fontweight="bold",
        color=COLORS["navy"],
        pad=5,
    )
    ax_rb2.annotate(
        "Evas 62 (Amb 55)",
        xy=(4, float(unh_q["qa_evasiveness"].iloc[-1])),
        xytext=(2.15, 70.5),
        fontsize=7.9,
        fontweight="bold",
        color=COLORS["amber"],
        arrowprops=dict(arrowstyle="->", color=COLORS["amber"], lw=1.0),
    )

    OUTPUT_PNG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG_PATH, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)

    if PPT_IMAGES_DIR.exists():
        shutil.copy2(OUTPUT_PNG_PATH, PPT_IMAGES_DIR / OUTPUT_PNG_PATH.name)

    print(f"[OK] Saved: {OUTPUT_PNG_PATH}")
    if PPT_IMAGES_DIR.exists():
        print(f"[OK] Copied: {PPT_IMAGES_DIR / OUTPUT_PNG_PATH.name}")
    return OUTPUT_PNG_PATH


if __name__ == "__main__":
    plot_stock_cases()
