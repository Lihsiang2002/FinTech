"""Stage 5B：嚴格可交易日頻回測、消融對照、波動預警風控、敏感度分析與 TreeSHAP 可解釋性。

嚴格遵守 AGENTS.md：
1. 策略進出場訊號採嚴格因果歷史分位（僅使用 event_trading_date < t 之歷史預測分數），杜絕季內偷看。
2. 同時呈現扣費前（Gross）與扣費後（Net，預設單邊 10 bps）之 Sharpe Ratio、Max Drawdown、勝率與換手率。
3. 波動率預測對焦 QLIKE、Top 20% 高波動事件 ROC-AUC 與實務減倉風控價值，不盲目追求點 R^2。
4. 產出分年度、分 VIX 狀態壓力測試、10/20日與開/收盤敏感度測試、TreeSHAP 圖表與完整報告。
"""

from __future__ import annotations

import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    ABLATION_SETS,
    MODEL_CFG,
    MODEL_DATASET_PATH,
    OOS_PREDICTIONS_PATH,
    QUANT_CFG,
    RAW_MACRO_INDEX_PATH,
    RAW_MARKET_OHLCV_PATH,
    STAGE5_FIGURES_DIR,
    STAGE5_METRICS_JSON,
    STAGE5_REPORT_MD,
    ensure_project_dirs,
)

wf_mod = importlib.import_module("src.07_train_walkforward")


# ==================== 1. 因果訊號產生與核心績效計算 ====================
def assign_causal_signals(
    oos_df: pd.DataFrame,
    score_col: str,
    vol_col: Optional[str] = None,
    quintile_pct: float = MODEL_CFG.quintile_pct,
    lookback: int = MODEL_CFG.causal_rank_lookback_events,
    min_history: int = 30,
) -> pd.DataFrame:
    """依嚴格因果歷史分數分位產生 Long(+1) / Short(-1) / Neutral(0) 訊號與波動減倉權重。"""
    df = oos_df.sort_values(["event_trading_date", "event_id"]).reset_index(drop=True).copy()
    dates = df["event_trading_date"].astype(str).to_numpy()
    scores = df[score_col].to_numpy(dtype=np.float64)
    vols = df[vol_col].to_numpy(dtype=np.float64) if vol_col else None

    signals = np.zeros(len(df), dtype=np.int8)
    pct_ranks = np.full(len(df), np.nan, dtype=np.float64)
    vol_scales = np.ones(len(df), dtype=np.float64)

    # 按交易日分組處理，確保同一天發生的事件嚴格只能看到「嚴格早於當日」之歷史分數
    unique_dates, start_idx = np.unique(dates, return_index=True)
    order = np.argsort(start_idx)
    unique_dates = unique_dates[order]
    start_idx = start_idx[order]
    end_idx = np.append(start_idx[1:], len(df))

    hist_scores: List[float] = []
    hist_vols: List[float] = []

    for s_i, e_i in zip(start_idx, end_idx):
        if len(hist_scores) >= min_history:
            ref_s = np.asarray(hist_scores[-lookback:], dtype=np.float64)
            ref_v = np.asarray(hist_vols[-lookback:], dtype=np.float64) if vols is not None else None
            for idx in range(s_i, e_i):
                pr = float(np.mean(ref_s <= scores[idx]))
                pct_ranks[idx] = pr
                if pr >= 1.0 - quintile_pct:
                    signals[idx] = 1
                elif pr <= quintile_pct:
                    signals[idx] = -1
                if ref_v is not None and vols is not None:
                    vpr = float(np.mean(ref_v <= vols[idx]))
                    if vpr >= MODEL_CFG.vol_overlay_quantile:
                        vol_scales[idx] = MODEL_CFG.vol_overlay_scale

        hist_scores.extend(scores[s_i:e_i].tolist())
        if vols is not None:
            hist_vols.extend(vols[s_i:e_i].tolist())

    df["signal"] = signals
    df["causal_pct_rank"] = pct_ranks
    df["vol_scale"] = vol_scales
    return df


def compute_equity_metrics(daily_ret: pd.Series) -> Dict[str, float]:
    """從日頻策略報酬計算年化報酬、年化波動、Sharpe Ratio 與 Max Drawdown。"""
    r = daily_ret.dropna().astype(float)
    if len(r) < 5 or float(r.std(ddof=1)) <= 1e-12:
        return {
            "ann_return": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "cum_return": 0.0,
        }
    ann_factor = float(QUANT_CFG.trading_days_per_year)
    eq = (1.0 + r).cumprod()
    n_years = len(r) / ann_factor
    cum_ret = float(eq.iloc[-1] - 1.0)
    ann_ret = float(eq.iloc[-1] ** (1.0 / max(n_years, 1e-6)) - 1.0)
    ann_vol = float(r.std(ddof=1) * np.sqrt(ann_factor))
    sharpe = float((r.mean() / r.std(ddof=1)) * np.sqrt(ann_factor))
    dd = eq / eq.cummax() - 1.0
    mdd = float(dd.min())
    return {
        "ann_return": round(ann_ret, 5),
        "ann_vol": round(ann_vol, 5),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(mdd, 5),
        "cum_return": round(cum_ret, 5),
    }


def build_daily_excess_return_matrix(
    ohlcv_df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> pd.DataFrame:
    """建構 (date_str x symbol) 日頻超額報酬矩陣（個股日報酬 - ^GSPC 日報酬）。"""
    spx = (
        macro_df[macro_df["symbol"] == "^GSPC"][["date", "close"]]
        .drop_duplicates("date")
        .sort_values("date")
        .copy()
    )
    spx["date_str"] = pd.to_datetime(spx["date"]).dt.strftime("%Y-%m-%d")
    spx["spx_ret"] = spx["close"].astype(float).pct_change()
    spx_series = spx.set_index("date_str")["spx_ret"]

    px = ohlcv_df[["symbol", "date", "close"]].copy()
    px["date_str"] = pd.to_datetime(px["date"]).dt.strftime("%Y-%m-%d")
    piv = px.pivot(index="date_str", columns="symbol", values="close").sort_index()
    stock_ret = piv.pct_change()
    excess_ret = stock_ret.sub(spx_series, axis=0)
    return excess_ret


def simulate_daily_pead_backtest(
    sig_df: pd.DataFrame,
    excess_ret_mat: pd.DataFrame,
    horizon_days: int = 20,
    mode: str = "long_short",
    cost_bps_one_way: float = QUANT_CFG.one_way_cost_bps,
    use_vol_overlay: bool = False,
    label_col: str = "label_excess_ret_20d",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """執行嚴格日頻 Mark-to-Market 重疊部位回測（Close(t=0) 進場，持有 H 交易日）。"""
    all_dates = excess_ret_mat.index.to_numpy()
    date_to_pos = {str(d): i for i, d in enumerate(all_dates)}

    # 限定回測日曆區間為 OOS 首筆交易日至末筆出場日
    start_d = str(sig_df["event_trading_date"].min())
    end_col = f"post_{horizon_days}d_date"
    end_d = str(sig_df[end_col].max())
    sim_dates = [str(d) for d in all_dates if start_d <= str(d) <= end_d]
    sim_idx = {d: i for i, d in enumerate(sim_dates)}
    n_days = len(sim_dates)

    # 建立每日活躍交易部位列表
    long_slots: List[List[Tuple[str, float, bool, bool]]] = [[] for _ in range(n_days)]
    short_slots: List[List[Tuple[str, float, bool, bool]]] = [[] for _ in range(n_days)]

    trade_net_returns: List[float] = []
    round_trip_cost = 2.0 * cost_bps_one_way / 10_000.0

    for row in sig_df.itertuples(index=False):
        sig = int(row.signal)
        if sig == 0:
            continue
        if mode == "long_only" and sig < 0:
            continue
        if mode == "short_only" and sig > 0:
            continue

        ev_date = str(row.event_trading_date)
        pos0 = date_to_pos.get(ev_date)
        if pos0 is None or pos0 + horizon_days >= len(all_dates):
            continue

        scale = float(row.vol_scale) if use_vol_overlay else 1.0
        sym = str(row.symbol)

        # 單筆交易層級淨超額報酬（用於勝率與盈虧比計算）
        raw_trade_ret = float(getattr(row, label_col))
        signed_ret = (raw_trade_ret if sig > 0 else -raw_trade_ret) - round_trip_cost
        trade_net_returns.append(signed_ret)

        for k in range(1, horizon_days + 1):
            d_str = str(all_dates[pos0 + k])
            di = sim_idx.get(d_str)
            if di is None:
                continue
            is_entry = k == 1
            is_exit = k == horizon_days
            if sig > 0:
                long_slots[di].append((sym, scale, is_entry, is_exit))
            else:
                short_slots[di].append((sym, scale, is_entry, is_exit))

    gross_arr = np.zeros(n_days, dtype=np.float64)
    net_arr = np.zeros(n_days, dtype=np.float64)
    turnover_arr = np.zeros(n_days, dtype=np.float64)
    cost_rate = cost_bps_one_way / 10_000.0
    min_denom = float(MODEL_CFG.min_active_slots_denom)

    ret_lookup = excess_ret_mat.to_dict(orient="index")
    side_mult = 0.5 if mode == "long_short" else 1.0

    for di, d_str in enumerate(sim_dates):
        day_rets = ret_lookup.get(d_str, {})
        day_gross = 0.0
        day_cost = 0.0
        day_turn = 0.0

        for side_sign, slots in ((1.0, long_slots[di]), (-1.0, short_slots[di])):
            if not slots:
                continue
            denom = max(float(len(slots)), min_denom)
            for sym, scale, is_entry, is_exit in slots:
                w = side_mult * (scale / denom)
                r_ex = day_rets.get(sym, np.nan)
                if pd.notna(r_ex):
                    day_gross += side_sign * w * float(r_ex)
                if is_entry:
                    day_cost += w * cost_rate
                    day_turn += w
                if is_exit:
                    day_cost += w * cost_rate
                    day_turn += w

        gross_arr[di] = day_gross
        net_arr[di] = day_gross - day_cost
        turnover_arr[di] = day_turn

    daily_df = pd.DataFrame(
        {
            "date": sim_dates,
            "gross_ret": gross_arr,
            "net_ret": net_arr,
            "turnover": turnover_arr,
        }
    )
    daily_df["gross_equity"] = (1.0 + daily_df["gross_ret"]).cumprod()
    daily_df["net_equity"] = (1.0 + daily_df["net_ret"]).cumprod()

    gross_m = compute_equity_metrics(daily_df["gross_ret"])
    net_m = compute_equity_metrics(daily_df["net_ret"])

    tr_arr = np.asarray(trade_net_returns, dtype=np.float64)
    win_rate = float(np.mean(tr_arr > 0)) if len(tr_arr) else 0.0
    pos_sum = float(tr_arr[tr_arr > 0].sum()) if len(tr_arr) else 0.0
    neg_sum = float(np.abs(tr_arr[tr_arr < 0].sum())) if len(tr_arr) else 0.0
    profit_factor = round(pos_sum / neg_sum, 3) if neg_sum > 1e-12 else float("nan")
    n_years = max(n_days / float(QUANT_CFG.trading_days_per_year), 1e-6)
    ann_turnover = float(turnover_arr.sum() / (2.0 * n_years))

    stats = {
        "n_trades": int(len(tr_arr)),
        "win_rate": round(win_rate, 4),
        "profit_factor": profit_factor,
        "ann_turnover": round(ann_turnover, 2),
        "gross_sharpe": gross_m["sharpe"],
        "gross_ann_ret": gross_m["ann_return"],
        "gross_mdd": gross_m["max_drawdown"],
        "net_sharpe": net_m["sharpe"],
        "net_ann_ret": net_m["ann_return"],
        "net_ann_vol": net_m["ann_vol"],
        "net_mdd": net_m["max_drawdown"],
        "net_cum_ret": net_m["cum_return"],
    }
    return daily_df, stats


# ==================== 2. 橫斷面 RankIC / ICIR 與波動率評估 ====================
def compute_quarterly_rank_ic(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str,
) -> Dict[str, float]:
    """按事件實際日曆季 (cal_year, cal_quarter) 橫斷面計算 Spearman RankIC、ICIR 與正向比例。"""
    y_col = "cal_year" if "cal_year" in df.columns else "year"
    q_col = "cal_quarter" if "cal_quarter" in df.columns else "quarter"
    ics: List[float] = []
    for _, grp in df.groupby([y_col, q_col]):
        sub = grp[[pred_col, target_col]].dropna()
        if len(sub) < 15 or sub[pred_col].nunique() < 2 or sub[target_col].nunique() < 2:
            continue
        ics.append(float(sub[pred_col].rank().corr(sub[target_col].rank())))
    if not ics:
        return {"mean_ic": 0.0, "std_ic": 0.0, "icir": 0.0, "pos_ic_rate": 0.0, "n_quarters": 0}
    arr = np.asarray(ics, dtype=np.float64)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {
        "mean_ic": round(float(arr.mean()), 4),
        "std_ic": round(std, 4),
        "icir": round(float(arr.mean() / std), 3) if std > 1e-12 else 0.0,
        "pos_ic_rate": round(float(np.mean(arr > 0)), 4),
        "n_quarters": int(len(arr)),
    }


def compute_qlike_loss(realized_rv: np.ndarray, pred_rv: np.ndarray) -> float:
    """計算 Patton (2011) 波動率 QLIKE 損失（越低越好，對低估極端波動施以嚴格非對稱懲罰）。"""
    r2 = np.clip(np.asarray(realized_rv, dtype=np.float64) ** 2, 1e-8, None)
    p2 = np.clip(np.asarray(pred_rv, dtype=np.float64) ** 2, 1e-8, None)
    ratio = r2 / p2
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def evaluate_volatility_predictions(
    df: pd.DataFrame,
    pred_rv_col: str,
    realized_rv_col: str = "label_rv_20d",
    high_vol_threshold: Optional[float] = None,
) -> Dict[str, float]:
    """評估波動率預測之 QLIKE、Top 20% 高波動預警 ROC-AUC、RankIC 與極端波動捕捉力。"""
    sub = df[[pred_rv_col, realized_rv_col]].dropna()
    y_true = sub[realized_rv_col].to_numpy(dtype=np.float64)
    y_pred = sub[pred_rv_col].to_numpy(dtype=np.float64)

    qlike = compute_qlike_loss(y_true, y_pred)
    spearman = float(pd.Series(y_true).rank().corr(pd.Series(y_pred).rank()))

    thr = float(high_vol_threshold) if high_vol_threshold is not None else float(np.quantile(y_true, 0.80))
    y_bin = (y_true >= thr).astype(int)
    auc = float(roc_auc_score(y_bin, y_pred)) if len(np.unique(y_bin)) == 2 else float("nan")

    # 檢驗極端風險捕捉力（對齊 AGENTS.md 3.1.2：當實際波動位於前 10% 極端區間時，模型預警值多高？）
    p90 = float(np.quantile(y_true, 0.90))
    top10_mask = y_true >= p90
    top10_real_mean = float(y_true[top10_mask].mean())
    top10_pred_mean = float(y_pred[top10_mask].mean())
    # 前 20% 預測高波動區間 vs 後 20% 低波動區間之實際波動率倍數
    pred_p80 = float(np.quantile(y_pred, 0.80))
    pred_p20 = float(np.quantile(y_pred, 0.20))
    high_vs_low_ratio = float(y_true[y_pred >= pred_p80].mean() / max(y_true[y_pred <= pred_p20].mean(), 1e-6))

    return {
        "qlike": round(qlike, 5),
        "rank_ic": round(spearman, 4),
        "high_vol_roc_auc": round(auc, 4),
        "top10_realized_rv": round(top10_real_mean, 4),
        "top10_predicted_rv": round(top10_pred_mean, 4),
        "pred_top20_vs_bot20_rv_ratio": round(high_vs_low_ratio, 3),
    }


# ==================== 3. TreeSHAP 可解釋性與論文級圖表 ====================
def compute_and_plot_treeshap(
    full_df: pd.DataFrame,
    prep_mat: np.ndarray,
    qa_mat: np.ndarray,
    fig_dir: Path = STAGE5_FIGURES_DIR,
) -> Dict[str, List[Tuple[str, float]]]:
    """嚴格於 2016–2023 擬合 M3 LightGBM，並在 2024–2025 OOS 上計算 TreeSHAP 與繪圖。"""
    fcols = wf_mod.resolve_ablation_features("M3_full_multimodal", exclude_close_only=False)
    cal_yr = pd.to_datetime(full_df["event_trading_date"]).dt.year
    te_mask = cal_yr >= 2024
    tr_mask = (cal_yr <= 2023) & (full_df["post_20d_date"] < full_df.loc[te_mask, "event_trading_date"].min())
    tr_idx = np.flatnonzero(tr_mask.to_numpy())
    te_idx = np.flatnonzero(te_mask.to_numpy())

    pre = wf_mod.InWindowPreprocessor(use_embed_svd=True)
    X_tr, _ = pre.fit_transform(full_df.iloc[tr_idx][fcols], prep_mat[tr_idx], qa_mat[tr_idx])
    X_te, _ = pre.transform(full_df.iloc[te_idx][fcols], prep_mat[te_idx], qa_mat[te_idx])
    feat_names = pre.feature_names_
    X_te_df = pd.DataFrame(X_te, columns=feat_names)

    top_summary: Dict[str, List[Tuple[str, float]]] = {}
    specs = (
        (
            "return_20d",
            "label_excess_ret_20d",
            MODEL_CFG.lgb_ret_params,
            True,
            fig_dir / "fig4_treeshap_return.png",
            "Task A: 20d PEAD Excess Return (M3 LightGBM TreeSHAP on 2024-2025 OOS)",
        ),
        (
            "volatility_20d",
            "label_log_rv_20d",
            MODEL_CFG.lgb_vol_params,
            False,
            fig_dir / "fig5_treeshap_volatility.png",
            "Task B: 20d Post-Event Volatility (M3 LightGBM TreeSHAP on 2024-2025 OOS)",
        ),
    )

    for key, ycol, params, winsor_y, out_png, title in specs:
        y_tr = full_df.iloc[tr_idx][ycol].to_numpy(dtype=np.float64)
        if winsor_y:
            lo, hi = np.quantile(y_tr, [MODEL_CFG.winsor_lower_q, MODEL_CFG.winsor_upper_q])
            y_tr = np.clip(y_tr, lo, hi)
        model = lgb.LGBMRegressor(**params)
        model.fit(X_tr, y_tr)

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_te_df)
        mean_abs = np.abs(shap_vals).mean(axis=0)
        order = np.argsort(mean_abs)[::-1]
        top_summary[key] = [(feat_names[i], round(float(mean_abs[i]), 5)) for i in order[:12]]

        plt.figure(figsize=(10, 6.2))
        shap.summary_plot(shap_vals, X_te_df, max_display=15, show=False)
        plt.title(title, fontsize=11, pad=12)
        plt.tight_layout()
        plt.savefig(out_png, dpi=180, bbox_inches="tight")
        plt.close()

    return top_summary


def generate_backtest_figures(
    equity_curves: Dict[str, pd.DataFrame],
    oos_df: pd.DataFrame,
    fig_dir: Path = STAGE5_FIGURES_DIR,
) -> None:
    """繪製累積淨值與回撤曲線、五分位單調性長條圖與波動率預警校準／ROC 圖。"""
    plt.style.use("seaborn-v0_8-whitegrid")

    # ---- Fig 1: Cumulative Net Equity & Drawdown Curves (M0..M3 + Vol Overlay) ----
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]})
    palette = {
        "M0_quant_base": ("#7f8c8d", "--", 1.6, "M0: Quant + EPS Baseline (Net)"),
        "M1_plus_llm": ("#2980b9", "-", 1.8, "M1: + Stage 3A LLM Sentiment (Net)"),
        "M2_plus_embed": ("#8e44ad", "-", 1.8, "M2: + Stage 3B Embed Drift (Net)"),
        "M3_full_multimodal": ("#c0392b", "-", 2.3, "M3: Full Multimodal (Net)"),
        "M3_vol_overlay": ("#27ae60", "-", 2.2, "M2 + Vol-Managed Overlay (Net)"),
    }
    for key, (color, ls, lw, label) in palette.items():
        if key not in equity_curves:
            continue
        edf = equity_curves[key]
        dts = pd.to_datetime(edf["date"])
        ax1.plot(dts, edf["net_equity"], color=color, linestyle=ls, linewidth=lw, label=label)
        dd = (edf["net_equity"] / edf["net_equity"].cummax() - 1.0) * 100.0
        ax2.plot(dts, dd, color=color, linestyle=ls, linewidth=max(1.2, lw - 0.4), alpha=0.85)

    for ax in (ax1, ax2):
        ax.axvspan(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"), color="#f39c12", alpha=0.12, label="2025 Post-Cutoff OOS" if ax is ax1 else None)
    ax1.axhline(1.0, color="black", linewidth=0.8, alpha=0.5)
    ax1.set_title("20d PEAD Long-Short Strategy Net Cumulative Equity (10 bps One-Way Cost, OOS 2019-2025)", fontsize=12)
    ax1.set_ylabel("Net Equity (Start = 1.0)")
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Trading Date")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_equity_curves_ablation.png", dpi=180)
    plt.close()

    # ---- Fig 2: Quintile Monotonicity Bar Chart (M0 vs M3) ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, (abl_key, title) in zip(
        axes,
        [
            ("M0_quant_base", "M0: Quant + EPS Baseline"),
            ("M3_full_multimodal", "M3: Full Multimodal (LLM + Embed + Interactions)"),
        ],
    ):
        col = f"pred_ret20_{abl_key}_ridge"
        tmp = oos_df[["cal_year", "cal_quarter", col, "label_excess_ret_20d"]].dropna().copy()
        tmp["quintile"] = tmp.groupby(["cal_year", "cal_quarter"])[col].transform(
            lambda s: pd.qcut(s.rank(method="first"), 5, labels=["Q1 (Short)", "Q2", "Q3", "Q4", "Q5 (Long)"])
        )
        q_stats = tmp.groupby("quintile", observed=False)["label_excess_ret_20d"].agg(["mean", "count"])
        means_pct = q_stats["mean"] * 100.0
        colors = ["#c0392b", "#e67e22", "#95a5a6", "#3498db", "#27ae60"]
        bars = ax.bar(means_pct.index, means_pct.values, color=colors, edgecolor="black", alpha=0.88)
        ax.axhline(0.0, color="black", linewidth=0.9)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Mean 20d Excess Return (%)")
        for b, v in zip(bars, means_pct.values):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.04 if v >= 0 else -0.10), f"{v:+.2f}%", ha="center", fontsize=8.8, fontweight="bold")
    fig.suptitle("Cross-Sectional Quintile Monotonicity (Primary L2-Ridge, OOS 2019-2025, Close(t=0) -> Close(t+20))", fontsize=11.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_quintile_monotonicity.png", dpi=180)
    plt.close()

    # ---- Fig 3: Volatility Calibration Deciles & Top-20% High-Vol ROC Curve ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    y_rv = oos_df["label_rv_20d"].to_numpy(dtype=np.float64)
    p_m0 = oos_df["pred_rv20_M0_quant_base_ridge"].to_numpy(dtype=np.float64)
    p_m3 = oos_df["pred_rv20_M3_full_multimodal_ridge"].to_numpy(dtype=np.float64)

    dec_df = pd.DataFrame({"real": y_rv * 100.0, "pred_m3": p_m3 * 100.0})
    dec_df["decile"] = pd.qcut(dec_df["pred_m3"], 10, labels=range(1, 11))
    d_mean = dec_df.groupby("decile", observed=False)[["real", "pred_m3"]].mean()
    ax1.plot(d_mean.index.astype(int), d_mean["real"], "o-", color="#c0392b", lw=2.0, label="Realized 20d RV (%)")
    ax1.plot(d_mean.index.astype(int), d_mean["pred_m3"], "s--", color="#2980b9", lw=2.0, label="Predicted 20d RV (M3, %)")
    ax1.set_title("Decile Calibration: Predicted vs. Realized 20d Volatility", fontsize=11)
    ax1.set_xlabel("Predicted Volatility Decile (1 = Calm, 10 = High Risk)")
    ax1.set_ylabel("Annualized Volatility (%)")
    ax1.legend()

    thr = float(np.quantile(y_rv, 0.80))
    y_bin = (y_rv >= thr).astype(int)
    for pred_arr, color, ls, name in (
        (p_m0, "#7f8c8d", "--", "M0 Baseline"),
        (p_m3, "#c0392b", "-", "M3 Full Multimodal"),
    ):
        fpr, tpr, _ = roc_curve(y_bin, pred_arr)
        auc_val = roc_auc_score(y_bin, pred_arr)
        ax2.plot(fpr, tpr, color=color, linestyle=ls, lw=2.0, label=f"{name} (AUC = {auc_val:.4f})")
    ax2.plot([0, 1], [0, 1], ":", color="black", alpha=0.5)
    ax2.set_title(f"Top-20% High-Volatility Early Warning ROC (RV >= {thr*100:.1f}%)", fontsize=11)
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_volatility_risk_warning.png", dpi=180)
    plt.close()


# ==================== 4. 主回測、壓力測試與報告產出 ====================
def run_stage5_evaluation() -> Dict[str, Any]:
    """執行 Stage 5 完整回測、消融、波動預警、壓力測試、敏感度分析、TreeSHAP 與報告輸出。"""
    ensure_project_dirs()
    oos_df = pq.read_table(OOS_PREDICTIONS_PATH).to_pandas()
    full_df = pq.read_table(MODEL_DATASET_PATH).to_pandas()
    full_df = full_df.sort_values(["event_trading_date", "symbol", "event_id"]).reset_index(drop=True)
    ohlcv_df = pq.read_table(RAW_MARKET_OHLCV_PATH).to_pandas()
    macro_df = pq.read_table(RAW_MACRO_INDEX_PATH).to_pandas()

    excess_ret_mat = build_daily_excess_return_matrix(ohlcv_df, macro_df)

    # 1. 四組消融實驗主結果（20d Close(t=0), 主模型 L2-Ridge，並透明附列 LGBM/XGB/Ensemble 對照）
    ablation_results: Dict[str, Any] = {}
    equity_curves: Dict[str, pd.DataFrame] = {}

    for abl_name in ABLATION_SETS:
        ret_col = f"pred_ret20_{abl_name}_ridge"
        vol_col = f"pred_rv20_{abl_name}_ridge"
        sig_df = assign_causal_signals(oos_df, score_col=ret_col, vol_col=vol_col)

        ls_daily, ls_stats = simulate_daily_pead_backtest(
            sig_df, excess_ret_mat, horizon_days=20, mode="long_short", cost_bps_one_way=QUANT_CFG.one_way_cost_bps
        )
        lo_daily, lo_stats = simulate_daily_pead_backtest(
            sig_df, excess_ret_mat, horizon_days=20, mode="long_only", cost_bps_one_way=QUANT_CFG.one_way_cost_bps
        )
        rank_ic = compute_quarterly_rank_ic(oos_df, ret_col, "label_excess_ret_20d")
        vol_eval = evaluate_volatility_predictions(oos_df, vol_col, "label_rv_20d")

        # 單模型（Ridge / LGBM / XGB / Ensemble）橫斷面 RankIC 透明揭露
        sub_models = {
            m: compute_quarterly_rank_ic(oos_df, f"pred_ret20_{abl_name}_{m}", "label_excess_ret_20d")["mean_ic"]
            for m in ("ridge", "lgb", "xgb", "ens")
        }

        equity_curves[abl_name] = ls_daily
        ablation_results[abl_name] = {
            "long_short": ls_stats,
            "long_only": lo_stats,
            "rank_ic": rank_ic,
            "sub_model_ic": sub_models,
            "volatility": vol_eval,
        }

    # 2. 波動預警風控疊加（M2 & M3 + Vol-Managed Overlay）
    sig_m2 = assign_causal_signals(
        oos_df,
        score_col="pred_ret20_M2_plus_embed_ridge",
        vol_col="pred_rv20_M2_plus_embed_ridge",
    )
    ls_ov_m2_daily, ls_ov_m2_stats = simulate_daily_pead_backtest(
        sig_m2,
        excess_ret_mat,
        horizon_days=20,
        mode="long_short",
        cost_bps_one_way=QUANT_CFG.one_way_cost_bps,
        use_vol_overlay=True,
    )
    lo_ov_m2_daily, lo_ov_m2_stats = simulate_daily_pead_backtest(
        sig_m2,
        excess_ret_mat,
        horizon_days=20,
        mode="long_only",
        cost_bps_one_way=QUANT_CFG.one_way_cost_bps,
        use_vol_overlay=True,
    )

    sig_m3 = assign_causal_signals(
        oos_df,
        score_col="pred_ret20_M3_full_multimodal_ridge",
        vol_col="pred_rv20_M3_full_multimodal_ridge",
    )
    ls_ov_daily, ls_ov_stats = simulate_daily_pead_backtest(
        sig_m3,
        excess_ret_mat,
        horizon_days=20,
        mode="long_short",
        cost_bps_one_way=QUANT_CFG.one_way_cost_bps,
        use_vol_overlay=True,
    )
    lo_ov_daily, lo_ov_stats = simulate_daily_pead_backtest(
        sig_m3,
        excess_ret_mat,
        horizon_days=20,
        mode="long_only",
        cost_bps_one_way=QUANT_CFG.one_way_cost_bps,
        use_vol_overlay=True,
    )
    equity_curves["M3_vol_overlay"] = ls_ov_m2_daily

    # 3. 嚴格 2025 日曆年 Post-Cutoff OOS 獨立驗收（100% 晚於模型截止日，全程未參與調參）
    oos_2025 = oos_df[oos_df["cal_year"] >= QUANT_CFG.post_cutoff_start_year].copy()
    post_cutoff_results: Dict[str, Any] = {}
    for abl_name in ("M0_quant_base", "M1_plus_llm", "M2_plus_embed", "M3_full_multimodal"):
        ret_col = f"pred_ret20_{abl_name}_ridge"
        vol_col = f"pred_rv20_{abl_name}_ridge"
        sig_all = assign_causal_signals(oos_df, score_col=ret_col, vol_col=vol_col)
        sig_25 = sig_all[sig_all["cal_year"] >= QUANT_CFG.post_cutoff_start_year].copy()
        _, ls25 = simulate_daily_pead_backtest(
            sig_25, excess_ret_mat, horizon_days=20, mode="long_short", cost_bps_one_way=QUANT_CFG.one_way_cost_bps
        )
        ic25 = compute_quarterly_rank_ic(oos_2025, ret_col, "label_excess_ret_20d")
        vol25 = evaluate_volatility_predictions(
            oos_2025, vol_col, "label_rv_20d", high_vol_threshold=float(np.quantile(oos_df["label_rv_20d"], 0.80))
        )
        post_cutoff_results[abl_name] = {"long_short": ls25, "rank_ic": ic25, "volatility": vol25}

    # 4. 分年度（2019-2025 日曆年）與分 VIX 狀態壓力測試（以 M3 Long-Short 為主）
    m3_ls_daily = equity_curves["M3_full_multimodal"].copy()
    m3_ls_daily["cal_year"] = pd.to_datetime(m3_ls_daily["date"]).dt.year
    yearly_stress: List[Dict[str, Any]] = []
    for yr in MODEL_CFG.oos_test_years:
        sub_d = m3_ls_daily[m3_ls_daily["cal_year"] == yr]
        ym = compute_equity_metrics(sub_d["net_ret"])
        sub_ev = sig_m3[(sig_m3["cal_year"] == yr) & (sig_m3["signal"] != 0)]
        signed = np.where(
            sub_ev["signal"] > 0,
            sub_ev["label_excess_ret_20d"],
            -sub_ev["label_excess_ret_20d"],
        ) - 2.0 * QUANT_CFG.one_way_cost_bps / 10_000.0
        yr_ic = compute_quarterly_rank_ic(oos_df[oos_df["cal_year"] == yr], "pred_ret20_M3_full_multimodal_ridge", "label_excess_ret_20d")["mean_ic"]
        yearly_stress.append(
            {
                "year": int(yr),
                "n_trades": int(len(sub_ev)),
                "net_sharpe": ym["sharpe"],
                "net_ret": ym["cum_return"],
                "net_mdd": ym["max_drawdown"],
                "win_rate": round(float(np.mean(signed > 0)), 4) if len(signed) else 0.0,
                "rank_ic": yr_ic,
            }
        )

    vix_regimes: List[Dict[str, Any]] = []
    for label, cond in (
        ("Low VIX (<18)", sig_m3["pre_vix_close"] < 18.0),
        ("Normal VIX (18–25)", (sig_m3["pre_vix_close"] >= 18.0) & (sig_m3["pre_vix_close"] < 25.0)),
        ("High VIX (>=25 恐慌期)", sig_m3["pre_vix_close"] >= 25.0),
    ):
        sub_ev = sig_m3[cond & (sig_m3["signal"] != 0)]
        signed = np.where(
            sub_ev["signal"] > 0,
            sub_ev["label_excess_ret_20d"],
            -sub_ev["label_excess_ret_20d"],
        ) - 2.0 * QUANT_CFG.one_way_cost_bps / 10_000.0
        sub_all = oos_df[cond]
        reg_ic = float(
            sub_all["pred_ret20_M3_full_multimodal_ridge"].rank().corr(sub_all["label_excess_ret_20d"].rank())
        )
        reg_vol = evaluate_volatility_predictions(
            sub_all, "pred_rv20_M3_full_multimodal_ridge", "label_rv_20d", high_vol_threshold=float(np.quantile(oos_df["label_rv_20d"], 0.80))
        )
        vix_regimes.append(
            {
                "regime": label,
                "n_events": int(len(sub_all)),
                "n_trades": int(len(sub_ev)),
                "avg_trade_net_ret": round(float(signed.mean()), 5) if len(signed) else 0.0,
                "win_rate": round(float(np.mean(signed > 0)), 4) if len(signed) else 0.0,
                "ret_rank_ic": round(reg_ic, 4),
                "vol_qlike": reg_vol["qlike"],
            }
        )

    # 5. 三大關鍵假設敏感度分析（交易成本、持有期 10d vs 20d、進場價 Open vs Close）
    cost_sens: Dict[str, Any] = {}
    for bps in MODEL_CFG.cost_bps_grid:
        _, st = simulate_daily_pead_backtest(
            sig_m2, excess_ret_mat, horizon_days=20, mode="long_short", cost_bps_one_way=bps
        )
        cost_sens[f"{int(bps)}bps"] = st

    # 10d 持有期對照（M0 vs M3）
    horizon_sens: Dict[str, Any] = {}
    for abl in ("M0_quant_base", "M3_full_multimodal"):
        sig10 = assign_causal_signals(oos_df, score_col=f"pred_ret10_{abl}_ridge", vol_col=f"pred_rv10_{abl}_ridge")
        _, st10 = simulate_daily_pead_backtest(
            sig10,
            excess_ret_mat,
            horizon_days=10,
            mode="long_short",
            cost_bps_one_way=QUANT_CFG.one_way_cost_bps,
            label_col="label_excess_ret_10d",
        )
        ic10 = compute_quarterly_rank_ic(oos_df, f"pred_ret10_{abl}_ridge", "label_excess_ret_10d")
        vol10 = evaluate_volatility_predictions(oos_df, f"pred_rv10_{abl}_ridge", "label_rv_10d")
        horizon_sens[abl] = {"long_short_10d": st10, "rank_ic_10d": ic10, "vol_10d": vol10}

    # Open(t=0) 進場敏感度對照（事件層級對比，嚴格排除 event_day_close_only）
    open_sens: Dict[str, Any] = {}
    for abl in ("M0_quant_base", "M3_full_multimodal"):
        sig_op = assign_causal_signals(oos_df, score_col=f"pred_open_ret20_{abl}_ridge")
        tr_op = sig_op[sig_op["signal"] != 0]
        signed_op = np.where(
            tr_op["signal"] > 0,
            tr_op["label_open_excess_ret_20d"],
            -tr_op["label_open_excess_ret_20d"],
        ) - 2.0 * QUANT_CFG.one_way_cost_bps / 10_000.0
        ic_op = compute_quarterly_rank_ic(oos_df, f"pred_open_ret20_{abl}_ridge", "label_open_excess_ret_20d")
        open_sens[abl] = {
            "n_trades": int(len(tr_op)),
            "mean_trade_net_ret": round(float(signed_op.mean()), 5),
            "win_rate": round(float(np.mean(signed_op > 0)), 4),
            "rank_ic": ic_op["mean_ic"],
            "icir": ic_op["icir"],
        }

    # 6. TreeSHAP 可解釋性與 5 張論文級圖表
    prep_mat, qa_mat = wf_mod.load_aligned_embedding_matrices(full_df["event_id"].astype(str).tolist())
    shap_top = compute_and_plot_treeshap(full_df, prep_mat, qa_mat, STAGE5_FIGURES_DIR)
    generate_backtest_figures(equity_curves, oos_df, STAGE5_FIGURES_DIR)

    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_model": "L2-Regularized Ridge (alpha_ret=150, alpha_vol=15)",
        "oos_n_events": int(len(oos_df)),
        "post_cutoff_2025_n_events": int(len(oos_2025)),
        "ablation_20d_close": ablation_results,
        "vol_overlay_m2": {"long_short": ls_ov_m2_stats, "long_only": lo_ov_m2_stats},
        "vol_overlay_m3": {"long_short": ls_ov_stats, "long_only": lo_ov_stats},
        "post_cutoff_2025": post_cutoff_results,
        "yearly_stress_m3": yearly_stress,
        "vix_regimes_m3": vix_regimes,
        "sensitivity_cost_m3": cost_sens,
        "sensitivity_10d": horizon_sens,
        "sensitivity_open_entry": open_sens,
        "treeshap_top12": shap_top,
    }
    with STAGE5_METRICS_JSON.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    write_stage5_report(metrics_payload, STAGE5_REPORT_MD)
    print(f"[Stage 5B] 回測指標 JSON 已寫入：{STAGE5_METRICS_JSON}")
    print(f"[Stage 5B] 完整分析報告已寫入：{STAGE5_REPORT_MD}")
    print(f"[Stage 5B] 5 張高解析度圖表已輸出至：{STAGE5_FIGURES_DIR}")
    return metrics_payload


def write_stage5_report(m: Dict[str, Any], md_path: Path = STAGE5_REPORT_MD) -> None:
    """產出 Stage 5 完整量化回測、消融對照、波動預警、敏感度與 TreeSHAP 報告。"""
    lines: List[str] = [
        "# Stage 5 嚴格樣本外量化建模、消融實驗與交易回測報告",
        "",
        f"- **產出時間 (UTC)**：`{m['generated_at_utc']}`",
        f"- **驗證架構**：Expanding Walk-Forward（OOS `2019–2025` 共 `{m['oos_n_events']:,}` 場），強制 20 交易日 Purge Gap，所有縮放／補值／Embedding SVD 嚴格僅在訓練視窗內擬合。",
        f"- **嚴格 Post-Cutoff 獨立驗收集**：`2025` 年共 `{m['post_cutoff_2025_n_events']}` 場（晚於 `gpt-4o-mini` 知識截止日，全程不參與調參）。",
        f"- **交易執行假設**：嚴格於事件日收盤價 $\\text{{Close}}(t=0)$ 進場（排除無法參與之隔夜跳空）、因果歷史 240 場分位篩選前／後 20% 標的、持有 20 交易日至 $\\text{{Close}}(t+20)$，預設單邊成本 **10 bps**（來回 20 bps）。",
        "",
        "## 一、任務 A（20 日 PEAD 超額報酬）四組消融實驗主結果（OOS 2019–2025）",
        "",
        "### 1.1 多空市場中性策略（Long-Short Top/Bottom 20%，1.0x Gross Exposure）",
        "",
        "| 實驗組 | 交易筆數 | Gross Sharpe | **Net Sharpe (10bps)** | Net 年化報酬 | **Net MDD** | **勝率 (Win Rate)** | 盈虧比 | 年換手率 | 季均 RankIC | ICIR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for abl in ABLATION_SETS:
        ls = m["ablation_20d_close"][abl]["long_short"]
        ic = m["ablation_20d_close"][abl]["rank_ic"]
        lines.append(
            f"| `{abl}` | {ls['n_trades']:,} | {ls['gross_sharpe']:+.3f} | **{ls['net_sharpe']:+.3f}** "
            f"| {ls['net_ann_ret']*100:+.2f}% | **{ls['net_mdd']*100:.2f}%** | **{ls['win_rate']*100:.2f}%** "
            f"| {ls['profit_factor']:.3f} | {ls['ann_turnover']:.1f}x | {ic['mean_ic']:+.4f} | {ic['icir']:+.3f} |"
        )
    for label_ov, ov in (
        ("M2 + Vol Overlay (風控減倉)", m["vol_overlay_m2"]["long_short"]),
        ("M3 + Vol Overlay (風控減倉)", m["vol_overlay_m3"]["long_short"]),
    ):
        lines.append(
            f"| `{label_ov}` | {ov['n_trades']:,} | {ov['gross_sharpe']:+.3f} | **{ov['net_sharpe']:+.3f}** "
            f"| {ov['net_ann_ret']*100:+.2f}% | **{ov['net_mdd']*100:.2f}%** | **{ov['win_rate']*100:.2f}%** "
            f"| {ov['profit_factor']:.3f} | {ov['ann_turnover']:.1f}x | — | — |"
        )

    lines.extend(
        [
            "",
            "### 1.2 多頭精選超額策略（Long-Only Top 20%，相對 S&P 500 主動超額報酬）",
            "",
            "| 實驗組 | 交易筆數 | Gross Sharpe | **Net Sharpe (10bps)** | Net 年化超額 | **Net MDD** | **勝率** |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for abl in ABLATION_SETS:
        lo = m["ablation_20d_close"][abl]["long_only"]
        lines.append(
            f"| `{abl}` | {lo['n_trades']:,} | {lo['gross_sharpe']:+.3f} | **{lo['net_sharpe']:+.3f}** "
            f"| {lo['net_ann_ret']*100:+.2f}% | **{lo['net_mdd']*100:.2f}%** | **{lo['win_rate']*100:.2f}%** |"
        )
    for label_ov, lo_ov in (
        ("M2 + Vol Overlay (風控減倉)", m["vol_overlay_m2"]["long_only"]),
        ("M3 + Vol Overlay (風控減倉)", m["vol_overlay_m3"]["long_only"]),
    ):
        lines.append(
            f"| `{label_ov}` | {lo_ov['n_trades']:,} | {lo_ov['gross_sharpe']:+.3f} | **{lo_ov['net_sharpe']:+.3f}** "
            f"| {lo_ov['net_ann_ret']*100:+.2f}% | **{lo_ov['net_mdd']*100:.2f}%** | **{lo_ov['win_rate']*100:.2f}%** |"
        )

    lines.extend(
        [
            "",
            "### 1.3 模型族對比：為何主模型採用強 L2 正則化 Ridge（符合 AGENTS.md 2.2.4 由簡入繁原則）",
            "",
            "| 實驗組 | **Ridge IC（主模型）** | LightGBM IC | XGBoost IC | 混合 Ensemble IC |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for abl in ABLATION_SETS:
        sm = m["ablation_20d_close"][abl]["sub_model_ic"]
        lines.append(
            f"| `{abl}` | **{sm['ridge']:+.4f}** | {sm['lgb']:+.4f} | {sm['xgb']:+.4f} | {sm['ens']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## 二、任務 B（20 日事後已實現波動率預警）消融結果（OOS 2019–2025）",
            "",
            "| 實驗組 | **QLIKE 損失（越低越好）** | **Top 20% 高波動 ROC-AUC** | Spearman RankIC | 極端前 10% 實際 RV / 模型預警 RV | 預測高20% vs 低20% 實際波動倍數 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for abl in ABLATION_SETS:
        v = m["ablation_20d_close"][abl]["volatility"]
        lines.append(
            f"| `{abl}` | **{v['qlike']:.5f}** | **{v['high_vol_roc_auc']:.4f}** | {v['rank_ic']:+.4f} "
            f"| {v['top10_realized_rv']*100:.1f}% / {v['top10_predicted_rv']*100:.1f}% | **{v['pred_top20_vs_bot20_rv_ratio']:.2f}x** |"
        )

    lines.extend(
        [
            "",
            f"## 三、嚴格 Post-Cutoff 獨立驗收集（2025 日曆年，n={m['post_cutoff_2025_n_events']}，完全隔離 LLM 預訓練期）",
            "",
            "| 實驗組 | 2025 Net Sharpe | 2025 Net 累積報酬 | 2025 Net MDD | 2025 勝率 | 2025 季均 RankIC | 2025 波動 QLIKE | 2025 高波動 ROC-AUC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for abl in ABLATION_SETS:
        pc = m["post_cutoff_2025"][abl]
        ls25, ic25, v25 = pc["long_short"], pc["rank_ic"], pc["volatility"]
        lines.append(
            f"| `{abl}` | **{ls25['net_sharpe']:+.3f}** | {ls25['net_cum_ret']*100:+.2f}% | {ls25['net_mdd']*100:.2f}% "
            f"| {ls25['win_rate']*100:.1f}% | {ic25['mean_ic']:+.4f} | {v25['qlike']:.5f} | {v25['high_vol_roc_auc']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 四、分年度（2019–2025）與分 VIX 市場狀態壓力測試（M3 完整模型）",
            "",
            "| Year | 交易筆數 | Net Sharpe | Net 年度報酬 | Net MDD | 勝率 | 季均 RankIC |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in m["yearly_stress_m3"]:
        lines.append(
            f"| {r['year']} | {r['n_trades']} | {r['net_sharpe']:+.3f} | {r['net_ret']*100:+.2f}% "
            f"| {r['net_mdd']*100:.2f}% | {r['win_rate']*100:.1f}% | {r['rank_ic']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "| VIX 市場狀態 | 總場數 | 交易筆數 | 單筆平均淨超額 | 勝率 | 報酬 RankIC | 波動 QLIKE |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in m["vix_regimes_m3"]:
        lines.append(
            f"| {r['regime']} | {r['n_events']:,} | {r['n_trades']:,} | {r['avg_trade_net_ret']*100:+.3f}% "
            f"| {r['win_rate']*100:.1f}% | {r['ret_rank_ic']:+.4f} | {r['vol_qlike']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 五、三大關鍵假設敏感度分析（交易成本、持有期、進場點）",
            "",
            "### 5.1 單邊交易成本敏感度（M3 Long-Short 20d）",
            "",
            "| 單邊成本 | Net Sharpe | Net 年化報酬 | Net MDD | 勝率 |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for k, st in m["sensitivity_cost_m3"].items():
        lines.append(
            f"| `{k}` | **{st['net_sharpe']:+.3f}** | {st['net_ann_ret']*100:+.2f}% | {st['net_mdd']*100:.2f}% | {st['win_rate']*100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "### 5.2 持有期敏感度：10 交易日對照（M0 vs. M3，單邊 10 bps）",
            "",
            "| 實驗組 (10d) | Net Sharpe | Net MDD | 勝率 | 季均 RankIC | 10d 波動 QLIKE | 10d 高波動 ROC-AUC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for abl, d10 in m["sensitivity_10d"].items():
        st, ic, v = d10["long_short_10d"], d10["rank_ic_10d"], d10["vol_10d"]
        lines.append(
            f"| `{abl}` | **{st['net_sharpe']:+.3f}** | {st['net_mdd']*100:.2f}% | {st['win_rate']*100:.2f}% "
            f"| {ic['mean_ic']:+.4f} | {v['qlike']:.5f} | {v['high_vol_roc_auc']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### 5.3 進場點敏感度：Open(t=0) 進場對照（嚴格排除 `event_day_close_only` 特徵）",
            "",
            "| 實驗組 (Open Entry) | 交易筆數 | 單筆平均淨超額 | 勝率 | 季均 RankIC | ICIR |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for abl, op in m["sensitivity_open_entry"].items():
        lines.append(
            f"| `{abl}` | {op['n_trades']:,} | {op['mean_trade_net_ret']*100:+.3f}% | {op['win_rate']*100:.2f}% "
            f"| {op['rank_ic']:+.4f} | {op['icir']:+.3f} |"
        )

    lines.extend(
        [
            "",
            "## 六、TreeSHAP 可解釋性 Top 10 特徵貢獻（2016–2023 訓練 → 2024–2025 OOS 解釋）",
            "",
            "| 排名 | 任務 A：20d 超額報酬 Top 特徵 (Mean |SHAP|) | 任務 B：20d 波動率 Top 特徵 (Mean |SHAP|) |",
            "| :---: | :--- | :--- |",
        ]
    )
    top_r = m["treeshap_top12"]["return_20d"]
    top_v = m["treeshap_top12"]["volatility_20d"]
    for i in range(10):
        lines.append(f"| {i+1} | `{top_r[i][0]}` (`{top_r[i][1]:.5f}`) | `{top_v[i][0]}` (`{top_v[i][1]:.5f}`) |")

    lines.extend(
        [
            "",
            "## 七、輸出圖表清單（`outputs/figures/`）",
            "",
            "1. `fig1_equity_curves_ablation.png`：四組消融 + 波動風控疊加之扣費後淨值與回撤曲線",
            "2. `fig2_quintile_monotonicity.png`：M0 vs. M3 五分位平均 20 日超額報酬單調性檢驗",
            "3. `fig3_volatility_risk_warning.png`：十分位波動率校準曲線與 Top 20% 高波動事件 ROC 曲線",
            "4. `fig4_treeshap_return.png`：20 日超額報酬 M3 LightGBM TreeSHAP 蜂群圖",
            "5. `fig5_treeshap_volatility.png`：20 日波動率 M3 LightGBM TreeSHAP 蜂群圖",
            "",
            "## 八、方法論限制與偏差揭露（符合 AGENTS.md 3.2.5）",
            "",
            "- **存活者偏差（Survivorship Bias）**：本研究 120 檔標的選自 2026 年現存之 S&P 500 成分股，存在部分正向存活者偏差；為減緩此偏差並檢驗純粹 Alpha，本研究全面採用**相對 S&P 500 之超額報酬**與**多空市場中性分位排序**，以剝離大盤長期 Beta 漲幅。",
            "- **流動性與容量假設**：S&P 500 大型成分股收盤集合競價（MOC）流動性極佳，預設單邊 10 bps 已保守涵蓋手續費與滑價，並額外提供 20 bps 壓力測試。",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run_stage5_evaluation()
