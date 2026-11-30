"""Stage 6：「聽音辨勢」三引擎多尺度 Portable Alpha 與主動多頭嚴格回測引擎。

嚴格遵守 AGENTS.md：
1. 全訊號（Top 20% 門檻、5d 波動 P85 避雷紅燈、LLM 語義背離紅燈、反波動率中位數與組合目標波動縮放）
   100% 採嚴格因果計算（僅使用 event_trading_date < t 與過去已實現日報酬），絕不偷看未來。
2. 嚴格自 Close(t=0) 進場持有 20 交易日（排除隔夜跳空），完整計入個股單邊 10 bps ＋ SPY 對沖端摩擦成本
   以及目標波動調倉摩擦成本，同時輸出扣費前（Gross）與扣費後（Net）完整指標。
3. 透過 Level 0 -> Level 1 -> Level 2 -> Level 3 四階遞進消融與單一元件邊際拆解，
   客觀量化「20d LLM+Embedding 選股」、「20d V3 波動定倉」與「5d S3 首週避雷／語義否決」各自貢獻。
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    MODEL_DATASET_PATH,
    OOS_PREDICTIONS_20D_SV_PATH,
    OOS_PREDICTIONS_5D_PATH,
    OOS_PREDICTIONS_PATH,
    QUANT_CFG,
    RAW_MACRO_INDEX_PATH,
    RAW_MARKET_OHLCV_PATH,
    STAGE5_FIGURES_DIR,
    STAGE6_METRICS_JSON,
    STAGE6_REPORT_MD,
    STRAT_CFG,
    ensure_project_dirs,
)

bt_mod = importlib.import_module("src.08_backtest_and_explain")


@dataclass(frozen=True)
class StrategySpec:
    """單一回測策略組態規格（集中於設定，禁止散落硬編碼）。"""

    name: str
    ret_col: str
    vol20_col: str
    vol5_col: str
    use_risk_adj_rank: bool = False
    use_inv_vol_sizing: bool = False
    use_5d_shock_veto: bool = False
    use_semantic_veto: bool = False
    use_vol_targeting: bool = False
    hedge_mode: str = "dollar"  # "dollar" (1.0x SPY) 或 "beta" (pre_beta_60d)


# ==================== 1. 資料對齊與日頻報酬矩陣 ====================
def load_stage6_oos_panel() -> pd.DataFrame:
    """合併 20d 報酬、升級版 20d 波動（V3）、5d 波動（S3/S1b）與事前狀態特徵，驗證零錯位。"""
    p_orig = pq.read_table(OOS_PREDICTIONS_PATH).to_pandas()
    p_20sv = pq.read_table(OOS_PREDICTIONS_20D_SV_PATH).to_pandas()
    p_5d = pq.read_table(OOS_PREDICTIONS_5D_PATH).to_pandas()
    feat = pq.read_table(
        MODEL_DATASET_PATH,
        columns=["event_id", "pre_beta_60d", "opt_vs_trailing_4q_mean", "event_day_ret"],
    ).to_pandas()

    cols_20sv = [
        "event_id",
        "p20vol_V0_quant_20d_sv_ridge_cv",
        "p20vol_V3_full_20d_sv_ridge_cv",
        "p20vol_V3_full_20d_sv_ens_vol",
    ]
    cols_5d = [
        "event_id",
        "p5vol_S0_quant_5d_ridge_cv",
        "p5vol_S1b_llm_short_mm_5d_ens_vol",
        "p5vol_S3_full_5d_ens_vol",
    ]

    df = p_orig.merge(p_20sv[cols_20sv], on="event_id", how="inner")
    df = df.merge(p_5d[cols_5d], on="event_id", how="inner")
    df = df.merge(feat, on="event_id", how="inner")
    assert len(df) == len(p_orig), f"Stage 6 OOS 合併筆數異常：{len(df)} vs {len(p_orig)}"
    assert df["event_id"].is_unique, "Stage 6 OOS 存在重複 event_id！"
    return df.sort_values(["event_trading_date", "event_id"]).reset_index(drop=True)


def build_daily_return_panels(
    ohlcv_df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """建構日頻個股報酬矩陣 (date_str x symbol) 與 ^GSPC 日報酬序列。"""
    spx = (
        macro_df[macro_df["symbol"] == "^GSPC"][["date", "close"]]
        .drop_duplicates("date")
        .sort_values("date")
        .copy()
    )
    spx["date_str"] = pd.to_datetime(spx["date"]).dt.strftime("%Y-%m-%d")
    spx["spx_ret"] = spx["close"].astype(float).pct_change()
    spx_ret = spx.set_index("date_str")["spx_ret"]

    px = ohlcv_df[["symbol", "date", "close"]].copy()
    px["date_str"] = pd.to_datetime(px["date"]).dt.strftime("%Y-%m-%d")
    piv = px.pivot(index="date_str", columns="symbol", values="close").sort_index()
    stock_ret = piv.pct_change().reindex(spx_ret.index)
    return stock_ret, spx_ret


# ==================== 2. 嚴格因果三引擎訊號與避雷閘門 ====================
def assign_three_engine_signals(
    oos_df: pd.DataFrame,
    spec: StrategySpec,
    top_pct: float = STRAT_CFG.top_pct,
    lookback: int = STRAT_CFG.causal_lookback_events,
    min_history: int = STRAT_CFG.causal_min_history,
) -> pd.DataFrame:
    """按交易日嚴格因果產生進場訊號、雙紅燈避雷標記與反波動率權重倍數（僅用 < t 之歷史事件）。"""
    df = oos_df.sort_values(["event_trading_date", "event_id"]).reset_index(drop=True).copy()
    n = len(df)
    dates = df["event_trading_date"].astype(str).to_numpy()
    pred_ret = df[spec.ret_col].to_numpy(dtype=np.float64)
    vol20 = np.clip(df[spec.vol20_col].to_numpy(dtype=np.float64), 0.05, 2.0)
    vol5 = np.clip(df[spec.vol5_col].to_numpy(dtype=np.float64), 0.05, 2.0)
    opt = df["optimism_score"].to_numpy(dtype=np.float64)
    amb = df["ambiguity_score"].to_numpy(dtype=np.float64)

    rank_score = (pred_ret / vol20) if spec.use_risk_adj_rank else pred_ret

    raw_selected = np.zeros(n, dtype=bool)
    veto_5d = np.zeros(n, dtype=bool)
    veto_sem = np.zeros(n, dtype=bool)
    signal = np.zeros(n, dtype=np.int8)
    raw_mult = np.zeros(n, dtype=np.float64)

    _, start_idx = np.unique(dates, return_index=True)
    start_idx = np.sort(start_idx)
    end_idx = np.append(start_idx[1:], n)

    hist_score: List[float] = []
    hist_v20: List[float] = []
    hist_v5: List[float] = []
    hist_opt: List[float] = []
    hist_amb: List[float] = []

    for s_i, e_i in zip(start_idx, end_idx):
        if len(hist_score) >= min_history:
            ref_sc = np.asarray(hist_score[-lookback:], dtype=np.float64)
            ref_v20 = np.asarray(hist_v20[-lookback:], dtype=np.float64)
            ref_v5 = np.asarray(hist_v5[-lookback:], dtype=np.float64)
            ref_opt = np.asarray(hist_opt[-lookback:], dtype=np.float64)
            ref_amb = np.asarray(hist_amb[-lookback:], dtype=np.float64)
            med_v20 = float(np.median(ref_v20))

            for idx in range(s_i, e_i):
                pr_sc = float(np.mean(ref_sc <= rank_score[idx]))
                if pr_sc >= 1.0 - top_pct:
                    raw_selected[idx] = True
                    v5_flag = spec.use_5d_shock_veto and (
                        float(np.mean(ref_v5 <= vol5[idx])) >= STRAT_CFG.shock_5d_veto_quantile
                    )
                    sem_flag = spec.use_semantic_veto and (
                        float(np.mean(ref_opt <= opt[idx])) <= STRAT_CFG.sem_opt_low_quantile
                        and float(np.mean(ref_amb <= amb[idx])) >= STRAT_CFG.sem_amb_high_quantile
                    )
                    veto_5d[idx] = v5_flag
                    veto_sem[idx] = sem_flag

                    if not (v5_flag or sem_flag):
                        signal[idx] = 1
                        if spec.use_inv_vol_sizing:
                            raw_mult[idx] = float(
                                np.clip(
                                    med_v20 / vol20[idx],
                                    STRAT_CFG.inv_vol_clip_min,
                                    STRAT_CFG.inv_vol_clip_max,
                                )
                            )
                        else:
                            raw_mult[idx] = 1.0

        # 當日收盤結束後方併入歷史池，嚴格杜絕同日或未來資訊滲漏
        hist_score.extend(rank_score[s_i:e_i].tolist())
        hist_v20.extend(vol20[s_i:e_i].tolist())
        hist_v5.extend(vol5[s_i:e_i].tolist())
        hist_opt.extend(opt[s_i:e_i].tolist())
        hist_amb.extend(amb[s_i:e_i].tolist())

    df["rank_score"] = rank_score
    df["raw_selected"] = raw_selected
    df["veto_5d_shock"] = veto_5d
    df["veto_semantic"] = veto_sem
    df["signal"] = signal
    df["raw_mult"] = raw_mult
    return df


# ==================== 3. 嚴格日頻 Mark-to-Market 回測引擎 ====================
def compute_extended_equity_metrics(
    daily_ret: pd.Series,
    bench_ret: Optional[pd.Series] = None,
) -> Dict[str, float]:
    """計算年化報酬、年化波動、Sharpe、Sortino、Calmar、MDD 與相對基準 IR。"""
    base = bt_mod.compute_equity_metrics(daily_ret)
    r = daily_ret.dropna().astype(float)
    ann_factor = float(QUANT_CFG.trading_days_per_year)
    neg = r[r < 0.0]
    down_std = float(np.sqrt(np.mean(neg**2))) if len(neg) > 1 else 0.0
    sortino = float((r.mean() / down_std) * np.sqrt(ann_factor)) if down_std > 1e-12 else 0.0
    calmar = float(base["ann_return"] / abs(base["max_drawdown"])) if base["max_drawdown"] < -1e-9 else 0.0
    out = {
        **base,
        "sortino": round(sortino, 4),
        "calmar": round(calmar, 4),
    }
    if bench_ret is not None:
        aligned = pd.concat([r.rename("p"), bench_ret.rename("b")], axis=1).dropna()
        diff = aligned["p"] - aligned["b"]
        d_std = float(diff.std(ddof=1)) if len(diff) > 5 else 0.0
        ir = float((diff.mean() / d_std) * np.sqrt(ann_factor)) if d_std > 1e-12 else 0.0
        out["info_ratio_vs_spx"] = round(ir, 4)
    return out


def simulate_stage6_backtest(
    sig_df: pd.DataFrame,
    stock_ret_mat: pd.DataFrame,
    spx_ret_series: pd.Series,
    mode: str = "portable_alpha",
    hedge_mode: str = "dollar",
    use_vol_targeting: bool = False,
    stock_cost_bps: float = STRAT_CFG.stock_cost_bps_one_way,
    spy_cost_bps: float = STRAT_CFG.spy_hedge_cost_bps_one_way,
    hold_days: int = STRAT_CFG.hold_days,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """執行嚴格日頻 Mark-to-Market 重疊部位回測（含個股、SPY 對沖與目標波動調倉成本）。"""
    all_dates = [str(d) for d in spx_ret_series.index]
    date_to_pos = {d: i for i, d in enumerate(all_dates)}

    start_d = str(sig_df["event_trading_date"].min())
    end_d = str(sig_df["post_20d_date"].max())
    sim_dates = [d for d in all_dates if start_d <= d <= end_d]
    sim_idx = {d: i for i, d in enumerate(sim_dates)}
    n_days = len(sim_dates)

    # 預先為每日建構活躍多單部位：(symbol, raw_mult, hedge_ratio, is_entry, is_exit)
    active_slots: List[List[Tuple[str, float, float, bool, bool]]] = [[] for _ in range(n_days)]
    trade_net_rets: List[float] = []
    stock_cost_rate = stock_cost_bps / 10_000.0
    spy_cost_rate = spy_cost_bps / 10_000.0

    for row in sig_df.itertuples(index=False):
        if int(row.signal) != 1:
            continue
        ev_d = str(row.event_trading_date)
        pos = date_to_pos.get(ev_d)
        if pos is None or pos + hold_days >= len(all_dates):
            continue
        sym = str(row.symbol)
        if sym not in stock_ret_mat.columns:
            continue

        mult = float(row.raw_mult)
        raw_beta = float(row.pre_beta_60d) if pd.notna(row.pre_beta_60d) else 1.0
        h_ratio = (
            float(np.clip(raw_beta, STRAT_CFG.beta_clip_min, STRAT_CFG.beta_clip_max))
            if (mode == "portable_alpha" and hedge_mode == "beta")
            else (1.0 if mode == "portable_alpha" else 0.0)
        )

        # 單筆交易扣費後報酬（供勝率、盈虧比統計）
        if mode == "portable_alpha":
            gross_trade = float(row.label_ret_20d) - h_ratio * float(row.label_spx_ret_20d)
            rt_cost = 2.0 * (stock_cost_rate + h_ratio * spy_cost_rate)
        else:
            gross_trade = float(row.label_ret_20d)
            rt_cost = 2.0 * stock_cost_rate
        trade_net_rets.append(gross_trade - rt_cost)

        for step in range(1, hold_days + 1):
            d_str = all_dates[pos + step]
            di = sim_idx.get(d_str)
            if di is not None:
                active_slots[di].append((sym, mult, h_ratio, step == 1, step == hold_days))

    # 第一遍：計算每日未縮放總報酬與名目權重（供嚴格因果歷史波動估計）
    unscaled_gross = np.zeros(n_days, dtype=np.float64)
    gross_arr = np.zeros(n_days, dtype=np.float64)
    net_arr = np.zeros(n_days, dtype=np.float64)
    turnover_arr = np.zeros(n_days, dtype=np.float64)
    exposure_arr = np.zeros(n_days, dtype=np.float64)
    scale_arr = np.ones(n_days, dtype=np.float64)

    ann_sqrt = float(np.sqrt(QUANT_CFG.trading_days_per_year))
    target_vol = (
        STRAT_CFG.target_vol_portable_alpha if mode == "portable_alpha" else STRAT_CFG.target_vol_long_only
    )
    lb = STRAT_CFG.vol_target_lookback_days
    prev_scale = 1.0

    for di, d_str in enumerate(sim_dates):
        slots = active_slots[di]
        spx_r = float(spx_ret_series.loc[d_str]) if pd.notna(spx_ret_series.loc[d_str]) else 0.0

        # 嚴格因果目標波動縮放：僅使用 di-lb .. di-1 之過去報酬，絕不使用當日 di
        if use_vol_targeting and di >= lb:
            past_r = unscaled_gross[di - lb : di]
            real_v = float(np.std(past_r, ddof=1) * ann_sqrt)
            cur_scale = (
                float(np.clip(target_vol / real_v, STRAT_CFG.vol_target_min_scale, 1.0))
                if real_v > 1e-6
                else 1.0
            )
        else:
            cur_scale = 1.0
        scale_arr[di] = cur_scale

        if not slots:
            prev_scale = cur_scale
            continue

        total_mult = sum(s[1] for s in slots)
        denom = max(total_mult, float(STRAT_CFG.min_slots_denom))

        day_unscaled = 0.0
        day_gross = 0.0
        day_cost = 0.0
        day_turn = 0.0
        day_exp = 0.0

        for sym, mult, h_ratio, is_entry, is_exit in slots:
            w_base = min(STRAT_CFG.max_single_weight, mult / denom)
            w_eff = w_base * cur_scale
            r_stk = stock_ret_mat.at[d_str, sym]
            r_stk = 0.0 if pd.isna(r_stk) else float(r_stk)
            slot_r = (r_stk - h_ratio * spx_r) if mode == "portable_alpha" else r_stk

            day_unscaled += w_base * slot_r
            day_gross += w_eff * slot_r
            day_exp += w_eff

            unit_cost = stock_cost_rate + h_ratio * spy_cost_rate
            if is_entry:
                day_cost += w_eff * unit_cost
                day_turn += w_eff
            if is_exit:
                day_cost += w_eff * unit_cost
                day_turn += w_eff
            # 若目標波動縮放係數當日有變動，對續抱部位計入調倉成本（嚴禁免費再平衡！）
            if use_vol_targeting and (not is_entry) and abs(cur_scale - prev_scale) > 1e-6:
                rebal_w = w_base * abs(cur_scale - prev_scale)
                day_cost += rebal_w * unit_cost
                day_turn += rebal_w

        unscaled_gross[di] = day_unscaled
        gross_arr[di] = day_gross
        net_arr[di] = day_gross - day_cost
        turnover_arr[di] = day_turn
        exposure_arr[di] = day_exp
        prev_scale = cur_scale

    spx_sim = spx_ret_series.loc[sim_dates].fillna(0.0).to_numpy(dtype=np.float64)
    daily_df = pd.DataFrame(
        {
            "date": sim_dates,
            "gross_ret": gross_arr,
            "net_ret": net_arr,
            "spx_ret": spx_sim,
            "turnover": turnover_arr,
            "exposure": exposure_arr,
            "vol_scale": scale_arr,
        }
    )
    daily_df["gross_equity"] = (1.0 + daily_df["gross_ret"]).cumprod()
    daily_df["net_equity"] = (1.0 + daily_df["net_ret"]).cumprod()
    daily_df["spx_equity"] = (1.0 + daily_df["spx_ret"]).cumprod()

    bench = daily_df["spx_ret"] if mode == "long_only" else None
    gross_m = compute_extended_equity_metrics(daily_df["gross_ret"], bench_ret=bench)
    net_m = compute_extended_equity_metrics(daily_df["net_ret"], bench_ret=bench)

    tr_arr = np.asarray(trade_net_rets, dtype=np.float64)
    win_rate = float(np.mean(tr_arr > 0)) if len(tr_arr) else 0.0
    pos_sum = float(tr_arr[tr_arr > 0].sum()) if len(tr_arr) else 0.0
    neg_sum = float(np.abs(tr_arr[tr_arr < 0].sum())) if len(tr_arr) else 0.0
    profit_factor = round(pos_sum / neg_sum, 3) if neg_sum > 1e-12 else float("nan")
    mean_win = float(tr_arr[tr_arr > 0].mean()) if (tr_arr > 0).any() else 0.0
    mean_loss = float(np.abs(tr_arr[tr_arr < 0].mean())) if (tr_arr < 0).any() else 0.0
    payoff_ratio = round(mean_win / mean_loss, 3) if mean_loss > 1e-12 else float("nan")
    n_years = max(n_days / float(QUANT_CFG.trading_days_per_year), 1e-6)
    ann_turnover = float(turnover_arr.sum() / (2.0 * n_years))

    stats: Dict[str, Any] = {
        "n_candidates": int(sig_df["raw_selected"].sum()),
        "n_vetoed_5d": int(sig_df["veto_5d_shock"].sum()),
        "n_vetoed_sem": int(sig_df["veto_semantic"].sum()),
        "n_trades": int(len(tr_arr)),
        "win_rate": round(win_rate, 4),
        "profit_factor": profit_factor,
        "payoff_ratio": payoff_ratio,
        "mean_trade_net_ret": round(float(tr_arr.mean()), 5) if len(tr_arr) else 0.0,
        "avg_exposure": round(float(exposure_arr.mean()), 4),
        "ann_turnover": round(ann_turnover, 2),
        "gross_sharpe": gross_m["sharpe"],
        "gross_ann_ret": gross_m["ann_return"],
        "gross_mdd": gross_m["max_drawdown"],
        "net_sharpe": net_m["sharpe"],
        "net_sortino": net_m["sortino"],
        "net_calmar": net_m["calmar"],
        "net_ann_ret": net_m["ann_return"],
        "net_ann_vol": net_m["ann_vol"],
        "net_mdd": net_m["max_drawdown"],
        "net_cum_ret": net_m["cum_return"],
    }
    if "info_ratio_vs_spx" in net_m:
        stats["info_ratio_vs_spx"] = net_m["info_ratio_vs_spx"]
    return daily_df, stats


# ==================== 4. 視覺化圖表生成 ====================
def plot_stage6_portable_alpha_figure(
    daily_curves: Dict[str, pd.DataFrame],
    level_stats: Dict[str, Dict[str, Any]],
    yearly_cmp: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """產出 2x2 Portable Alpha 四階遞進回測綜合圖。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.4), dpi=180)
    fig.patch.set_facecolor("white")

    styles = {
        "L0_M0_Quant": ("#7F8C8D", "--", 1.7, "Level 0: M0 Quant Baseline"),
        "L1_M3_Multimodal": ("#2E86AB", "-", 2.0, "Level 1: +20d M3 Multimodal"),
        "L2_Plus_20d_V3": ("#E67E22", "-", 2.1, "Level 2: +20d V3 Risk-Adj & InvVol"),
        "L3_Full_3Engine": ("#C0392B", "-", 2.6, "Level 3: Full 3-Engine (+5d Veto & VolTgt)"),
    }

    # (a) Net Cumulative Equity Curves
    ax = axes[0, 0]
    for k, (col, ls, lw, lbl) in styles.items():
        d = daily_curves[k]
        dt = pd.to_datetime(d["date"])
        st = level_stats[k]
        ax.plot(dt, d["net_equity"], color=col, ls=ls, lw=lw, label=f"{lbl} (SR={st['net_sharpe']:.2f}, Ret={st['net_cum_ret']*100:+.1f}%)")
    ax.axvspan(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-07-01"), color="#FDEBD0", alpha=0.55)
    ax.axhline(1.0, color="#444444", lw=0.7, ls=":")
    ax.set_ylabel("Net Equity (Start = 1.0, 10+2 bps Cost)", fontsize=8.6)
    ax.set_title("(a) Portable Alpha Net Equity Curves (OOS 2019-2025)", fontsize=10.3, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)
    ax.grid(alpha=0.25)

    # (b) Underwater Drawdown Curves: L0 vs L2 vs L3
    ax = axes[0, 1]
    for k in ("L0_M0_Quant", "L2_Plus_20d_V3", "L3_Full_3Engine"):
        col, ls, lw, lbl = styles[k]
        d = daily_curves[k]
        dt = pd.to_datetime(d["date"])
        dd = (d["net_equity"] / d["net_equity"].cummax() - 1.0) * 100.0
        ax.plot(dt, dd, color=col, ls=ls, lw=lw, label=f"{lbl} (MDD={level_stats[k]['net_mdd']*100:.1f}%)")
        if k == "L3_Full_3Engine":
            ax.fill_between(dt, dd, 0, color=col, alpha=0.14)
    ax.axhline(0.0, color="#444444", lw=0.7)
    ax.set_ylabel("Underwater Drawdown (%)", fontsize=8.6)
    ax.set_title("(b) Net Drawdown Protection Across Engine Upgrades", fontsize=10.3, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)
    ax.grid(alpha=0.25)

    # (c) Net Sharpe & Calmar Ladder
    ax = axes[1, 0]
    keys = list(styles.keys())
    short_lbl = ["L0\nM0 Quant", "L1\n+20d M3", "L2\n+20d V3", "L3\nFull 3-Eng"]
    x = np.arange(len(keys))
    sharpes = [level_stats[k]["net_sharpe"] for k in keys]
    calmars = [level_stats[k]["net_calmar"] for k in keys]
    mdds = [abs(level_stats[k]["net_mdd"]) * 100.0 for k in keys]
    b1 = ax.bar(x - 0.19, sharpes, width=0.36, color="#1B365D", label="Net Sharpe Ratio (Left)")
    b2 = ax.bar(x + 0.19, calmars, width=0.36, color="#2A9D8F", label="Net Calmar Ratio (Left)")
    for i in range(len(keys)):
        ax.text(x[i] - 0.19, sharpes[i] + 0.03, f"{sharpes[i]:.2f}", ha="center", fontsize=8.0, fontweight="bold", color="#1B365D")
        ax.text(x[i] + 0.19, calmars[i] + 0.03, f"{calmars[i]:.2f}", ha="center", fontsize=8.0, color="#1D6F63")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbl, fontsize=8.6)
    ax.set_ylabel("Risk-Adjusted Ratio (Sharpe / Calmar)", fontsize=8.6)
    ax.set_ylim(0, max(max(sharpes), max(calmars)) * 1.25)
    ax.grid(axis="y", alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(x, mdds, "o-", color="#C0392B", lw=2.2, label="|Max Drawdown| % (Right)")
    for i in range(len(keys)):
        ax2.annotate(f"{mdds[i]:.1f}%", (x[i], mdds[i]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8, color="#C0392B", fontweight="bold")
    ax2.set_ylabel("|Max Drawdown| (%)", fontsize=8.6, color="#C0392B")
    ax2.set_ylim(0, max(mdds) * 1.35)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)
    ax.set_title("(c) Marginal Contribution: Sharpe, Calmar & MDD Ladder", fontsize=10.3, fontweight="bold")

    # (d) Yearly Net Return: L0 vs L3
    ax = axes[1, 1]
    yrs = [str(r["year"]) for r in yearly_cmp]
    r_l0 = [r["l0_net_ret"] * 100.0 for r in yearly_cmp]
    r_l3 = [r["l3_net_ret"] * 100.0 for r in yearly_cmp]
    xy = np.arange(len(yrs))
    ax.bar(xy - 0.19, r_l0, width=0.36, color="#95A5A6", label="Level 0: M0 Quant")
    ax.bar(xy + 0.19, r_l3, width=0.36, color="#C0392B", label="Level 3: Full 3-Engine")
    for i in range(len(yrs)):
        ax.text(xy[i] + 0.19, r_l3[i] + (0.35 if r_l3[i] >= 0 else -0.85), f"{r_l3[i]:+.1f}%", ha="center", fontsize=7.6, fontweight="bold", color="#922B21")
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.set_xticks(xy)
    ax.set_xticklabels(yrs, fontsize=8.6)
    ax.set_ylabel("Calendar-Year Net Return (%)", fontsize=8.6)
    ax.set_title("(d) Calendar-Year Net Return (Incl. 2025 Post-Cutoff)", fontsize=10.3, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(pad=1.5)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_stage6_long_only_figure(
    lo_curves: Dict[str, pd.DataFrame],
    lo_stats: Dict[str, Dict[str, Any]],
    spx_stats: Dict[str, float],
    out_path: Path,
) -> None:
    """產出 Long-Only 主動多頭策略 vs. S&P 500 大盤基準淨值與回撤圖。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.7), dpi=180)
    fig.patch.set_facecolor("white")

    d_ref = lo_curves["L3_Full_3Engine"]
    dt = pd.to_datetime(d_ref["date"])
    ax1.plot(dt, d_ref["spx_equity"], color="#2C3E50", ls=":", lw=1.9, label=f"S&P 500 Buy&Hold (SR={spx_stats['sharpe']:.2f}, MDD={spx_stats['max_drawdown']*100:.1f}%)")
    for k, col, lbl in (
        ("L0_M0_Quant", "#7F8C8D", "L0: M0 Quant"),
        ("L1_M3_Multimodal", "#2E86AB", "L1: +20d M3"),
        ("L3_Full_3Engine", "#C0392B", "L3: Full 3-Engine"),
    ):
        d = lo_curves[k]
        st = lo_stats[k]
        ax1.plot(dt, d["net_equity"], color=col, lw=2.3 if k == "L3_Full_3Engine" else 1.7, label=f"{lbl} (SR={st['net_sharpe']:.2f}, MDD={st['net_mdd']*100:.1f}%)")
    ax1.set_ylabel("Net Equity (10 bps Cost, Cash=0%)", fontsize=8.6)
    ax1.set_title("(a) Long-Only Active Equity vs. S&P 500", fontsize=10.2, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)
    ax1.grid(alpha=0.25)

    dd_spx = (d_ref["spx_equity"] / d_ref["spx_equity"].cummax() - 1.0) * 100.0
    ax2.plot(dt, dd_spx, color="#2C3E50", ls=":", lw=1.7, label=f"S&P 500 (MDD={spx_stats['max_drawdown']*100:.1f}%)")
    for k, col, lbl in (
        ("L0_M0_Quant", "#7F8C8D", "L0: M0 Quant"),
        ("L3_Full_3Engine", "#C0392B", "L3: Full 3-Engine"),
    ):
        d = lo_curves[k]
        dd = (d["net_equity"] / d["net_equity"].cummax() - 1.0) * 100.0
        ax2.plot(dt, dd, color=col, lw=2.2 if k == "L3_Full_3Engine" else 1.6, label=f"{lbl} (MDD={lo_stats[k]['net_mdd']*100:.1f}%)")
    ax2.set_ylabel("Underwater Drawdown (%)", fontsize=8.6)
    ax2.set_title("(b) Long-Only Drawdown Comparison vs. S&P 500", fontsize=10.2, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)
    ax2.grid(alpha=0.25)

    plt.tight_layout(pad=1.3)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ==================== 5. 主流程執行與報告輸出 ====================
def run_stage6_backtest() -> Dict[str, Any]:
    """執行 Stage 6 三引擎回測、四階消融、元件邊際貢獻、壓力測試與敏感度分析。"""
    ensure_project_dirs()
    panel = load_stage6_oos_panel()
    ohlcv_df = pq.read_table(RAW_MARKET_OHLCV_PATH).to_pandas()
    macro_df = pq.read_table(RAW_MACRO_INDEX_PATH).to_pandas()
    stock_ret_mat, spx_ret_series = build_daily_return_panels(ohlcv_df, macro_df)

    # 核心四階遞進策略規格（固定預設參數，零測試集調參）
    specs: List[StrategySpec] = [
        StrategySpec(
            name="L0_M0_Quant",
            ret_col="pred_ret20_M0_quant_base_ridge",
            vol20_col="p20vol_V0_quant_20d_sv_ridge_cv",
            vol5_col="p5vol_S0_quant_5d_ridge_cv",
        ),
        StrategySpec(
            name="L1_M3_Multimodal",
            ret_col="pred_ret20_M3_full_multimodal_ridge",
            vol20_col="p20vol_V3_full_20d_sv_ridge_cv",
            vol5_col="p5vol_S3_full_5d_ens_vol",
        ),
        StrategySpec(
            name="L2_Plus_20d_V3",
            ret_col="pred_ret20_M3_full_multimodal_ridge",
            vol20_col="p20vol_V3_full_20d_sv_ridge_cv",
            vol5_col="p5vol_S3_full_5d_ens_vol",
            use_risk_adj_rank=True,
            use_inv_vol_sizing=True,
        ),
        StrategySpec(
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

    # 元件邊際拆解規格（精準隔離每個模型／風控閘門之獨立貢獻）
    marginal_specs: List[StrategySpec] = [
        StrategySpec(
            name="L1b_M2_Embed",
            ret_col="pred_ret20_M2_plus_embed_ridge",
            vol20_col="p20vol_V3_full_20d_sv_ridge_cv",
            vol5_col="p5vol_S3_full_5d_ens_vol",
        ),
        StrategySpec(
            name="L2a_Only_RiskAdjRank",
            ret_col="pred_ret20_M3_full_multimodal_ridge",
            vol20_col="p20vol_V3_full_20d_sv_ridge_cv",
            vol5_col="p5vol_S3_full_5d_ens_vol",
            use_risk_adj_rank=True,
            use_inv_vol_sizing=False,
        ),
        StrategySpec(
            name="L2b_Only_InvVolSizing",
            ret_col="pred_ret20_M3_full_multimodal_ridge",
            vol20_col="p20vol_V3_full_20d_sv_ridge_cv",
            vol5_col="p5vol_S3_full_5d_ens_vol",
            use_risk_adj_rank=False,
            use_inv_vol_sizing=True,
        ),
        StrategySpec(
            name="L3a_Plus_5dShockVeto",
            ret_col="pred_ret20_M3_full_multimodal_ridge",
            vol20_col="p20vol_V3_full_20d_sv_ridge_cv",
            vol5_col="p5vol_S3_full_5d_ens_vol",
            use_risk_adj_rank=True,
            use_inv_vol_sizing=True,
            use_5d_shock_veto=True,
        ),
        StrategySpec(
            name="L3b_Plus_SemVeto",
            ret_col="pred_ret20_M3_full_multimodal_ridge",
            vol20_col="p20vol_V3_full_20d_sv_ridge_cv",
            vol5_col="p5vol_S3_full_5d_ens_vol",
            use_risk_adj_rank=True,
            use_inv_vol_sizing=True,
            use_semantic_veto=True,
        ),
        StrategySpec(
            name="L3c_BothVetoes_NoVolTgt",
            ret_col="pred_ret20_M3_full_multimodal_ridge",
            vol20_col="p20vol_V3_full_20d_sv_ridge_cv",
            vol5_col="p5vol_S3_full_5d_ens_vol",
            use_risk_adj_rank=True,
            use_inv_vol_sizing=True,
            use_5d_shock_veto=True,
            use_semantic_veto=True,
            use_vol_targeting=False,
        ),
    ]

    pa_curves: Dict[str, pd.DataFrame] = {}
    pa_stats: Dict[str, Dict[str, Any]] = {}
    lo_curves: Dict[str, pd.DataFrame] = {}
    lo_stats: Dict[str, Dict[str, Any]] = {}
    sig_frames: Dict[str, pd.DataFrame] = {}

    for sp in specs:
        sdf = assign_three_engine_signals(panel, sp)
        sig_frames[sp.name] = sdf
        d_pa, st_pa = simulate_stage6_backtest(
            sdf, stock_ret_mat, spx_ret_series, mode="portable_alpha", use_vol_targeting=sp.use_vol_targeting
        )
        d_lo, st_lo = simulate_stage6_backtest(
            sdf, stock_ret_mat, spx_ret_series, mode="long_only", use_vol_targeting=sp.use_vol_targeting
        )
        pa_curves[sp.name] = d_pa
        pa_stats[sp.name] = st_pa
        lo_curves[sp.name] = d_lo
        lo_stats[sp.name] = st_lo

    marginal_pa_stats: Dict[str, Dict[str, Any]] = {}
    for sp in marginal_specs:
        sdf = assign_three_engine_signals(panel, sp)
        _, st_pa = simulate_stage6_backtest(
            sdf, stock_ret_mat, spx_ret_series, mode="portable_alpha", use_vol_targeting=sp.use_vol_targeting
        )
        marginal_pa_stats[sp.name] = st_pa

    # S&P 500 Buy & Hold 同期基準
    spx_bench = compute_extended_equity_metrics(lo_curves["L3_Full_3Engine"]["spx_ret"])

    # 敏感度測試：交易成本（0 / 10+2 / 10+10 / 20+2 bps）＋ Beta-Neutral 對沖
    sdf_l3 = sig_frames["L3_Full_3Engine"]
    cost_sensitivity: Dict[str, Any] = {}
    for cname, sc, hc in (
        ("0bps_gross", 0.0, 0.0),
        ("10_plus_2bps_primary", 10.0, 2.0),
        ("10_plus_10bps_symmetric", 10.0, 10.0),
        ("20_plus_2bps_high_slip", 20.0, 2.0),
    ):
        _, st = simulate_stage6_backtest(
            sdf_l3, stock_ret_mat, spx_ret_series, mode="portable_alpha", use_vol_targeting=True,
            stock_cost_bps=sc, spy_cost_bps=hc,
        )
        cost_sensitivity[cname] = st

    _, beta_hedge_l3 = simulate_stage6_backtest(
        sdf_l3, stock_ret_mat, spx_ret_series, mode="portable_alpha", hedge_mode="beta", use_vol_targeting=True
    )

    # 分年度與 2025 Post-Cutoff 壓力拆解（L0 vs L3）
    yearly_cmp: List[Dict[str, Any]] = []
    d_l0 = pa_curves["L0_M0_Quant"].copy()
    d_l3 = pa_curves["L3_Full_3Engine"].copy()
    d_l0["yr"] = pd.to_datetime(d_l0["date"]).dt.year
    d_l3["yr"] = pd.to_datetime(d_l3["date"]).dt.year
    for yr in sorted(d_l3["yr"].unique()):
        m0_y = compute_extended_equity_metrics(d_l0.loc[d_l0["yr"] == yr, "net_ret"])
        m3_y = compute_extended_equity_metrics(d_l3.loc[d_l3["yr"] == yr, "net_ret"])
        yearly_cmp.append(
            {
                "year": int(yr),
                "l0_net_sharpe": m0_y["sharpe"],
                "l0_net_ret": m0_y["cum_return"],
                "l0_net_mdd": m0_y["max_drawdown"],
                "l3_net_sharpe": m3_y["sharpe"],
                "l3_net_ret": m3_y["cum_return"],
                "l3_net_mdd": m3_y["max_drawdown"],
            }
        )

    # VIX 市場狀態拆解（依事件日進場 VIX，比較交易平均扣費報酬與勝率）
    vix_breakdown: List[Dict[str, Any]] = []
    rt_cost_pa = 2.0 * (STRAT_CFG.stock_cost_bps_one_way + STRAT_CFG.spy_hedge_cost_bps_one_way) / 10_000.0
    for rname, mask in (
        ("Low VIX (<18)", sdf_l3["pre_vix_close"] < 18.0),
        ("Normal VIX (18-25)", (sdf_l3["pre_vix_close"] >= 18.0) & (sdf_l3["pre_vix_close"] < 25.0)),
        ("High VIX (>=25)", sdf_l3["pre_vix_close"] >= 25.0),
    ):
        sub_tr = sdf_l3[mask & (sdf_l3["signal"] == 1)]
        net_r = sub_tr["label_excess_ret_20d"] - rt_cost_pa
        sub_veto = sdf_l3[mask & sdf_l3["raw_selected"] & (sdf_l3["signal"] == 0)]
        vix_breakdown.append(
            {
                "regime": rname,
                "n_trades": int(len(sub_tr)),
                "n_vetoed": int(len(sub_veto)),
                "win_rate": round(float((net_r > 0).mean()), 4) if len(net_r) else 0.0,
                "mean_trade_net_ret": round(float(net_r.mean()), 5) if len(net_r) else 0.0,
                "vetoed_mean_excess_ret": round(float(sub_veto["label_excess_ret_20d"].mean()), 5) if len(sub_veto) else 0.0,
                "vetoed_mean_rv20": round(float(sub_veto["label_rv_20d"].mean()), 4) if len(sub_veto) else 0.0,
            }
        )

    # 避雷閘門攔截稽核（檢視被紅燈擋掉的候選股 vs 通過的候選股）
    vetoed_df = sdf_l3[sdf_l3["raw_selected"] & (sdf_l3["signal"] == 0)].copy()
    passed_df = sdf_l3[sdf_l3["signal"] == 1].copy()
    worst_vetoed = (
        vetoed_df.sort_values("label_excess_ret_20d")
        .head(6)[["event_id", "symbol", "event_trading_date", "label_excess_ret_20d", "label_rv_20d", "veto_5d_shock", "veto_semantic"]]
        .to_dict(orient="records")
    )
    veto_audit = {
        "n_vetoed_total": int(len(vetoed_df)),
        "vetoed_mean_excess_ret_20d": round(float(vetoed_df["label_excess_ret_20d"].mean()), 5) if len(vetoed_df) else 0.0,
        "vetoed_mean_rv_20d": round(float(vetoed_df["label_rv_20d"].mean()), 4) if len(vetoed_df) else 0.0,
        "passed_mean_excess_ret_20d": round(float(passed_df["label_excess_ret_20d"].mean()), 5) if len(passed_df) else 0.0,
        "passed_mean_rv_20d": round(float(passed_df["label_rv_20d"].mean()), 4) if len(passed_df) else 0.0,
        "top_dodged_disasters": worst_vetoed,
    }

    metrics: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "oos_period": f"{d_l3['date'].iloc[0]} ~ {d_l3['date'].iloc[-1]}",
        "portable_alpha_levels": pa_stats,
        "portable_alpha_marginal": marginal_pa_stats,
        "long_only_levels": lo_stats,
        "spx_benchmark": spx_bench,
        "cost_sensitivity_l3": cost_sensitivity,
        "beta_hedge_l3": beta_hedge_l3,
        "yearly_comparison": yearly_cmp,
        "vix_regime_l3": vix_breakdown,
        "veto_audit_l3": veto_audit,
    }

    STAGE6_METRICS_JSON.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_stage6_report(metrics, STAGE6_REPORT_MD)

    fig_pa = STAGE5_FIGURES_DIR / "fig_stage6_portable_alpha_ablation.png"
    fig_lo = STAGE5_FIGURES_DIR / "fig_stage6_long_only_vs_spy.png"
    plot_stage6_portable_alpha_figure(pa_curves, pa_stats, yearly_cmp, fig_pa)
    plot_stage6_long_only_figure(lo_curves, lo_stats, spx_bench, fig_lo)

    print(f"[Stage 6] 指標 JSON：{STAGE6_METRICS_JSON}")
    print(f"[Stage 6] 報告 MD：{STAGE6_REPORT_MD}")
    print(f"[Stage 6] 圖表已輸出：{fig_pa.name}, {fig_lo.name}")
    return metrics


def write_stage6_report(m: Dict[str, Any], md_path: Path) -> None:
    """輸出 Stage 6 回測與模型邊際貢獻完整報告（Markdown）。"""
    lines: List[str] = [
        "# Stage 6 回測實證報告：「聽音辨勢」三引擎多尺度 Portable Alpha 策略",
        "",
        f"- **產出時間 (UTC)**：`{m['generated_at_utc']}`",
        f"- **嚴格 OOS 回測期間**：`{m['oos_period']}`（2019–2025 日曆年，含 2025 Post-Cutoff）",
        "- **交易規則**：`Close(t=0)` 進場持有 20 交易日（排除隔夜跳空），個股單邊 10 bps ＋ SPY 對沖 2 bps（含目標波動調倉成本），全部門檻嚴格因果計算。",
        "",
        "## 一、Portable Alpha 四階遞進消融績效（做多強股 ＋ 放空 SPY 對沖）",
        "",
        "| 策略階段 | 筆數 (攔截) | 勝率 | 盈虧比 | 扣費前 Sharpe | **扣費後 Sharpe** | **年化淨報酬** | 年化波動 | **最大回撤 MDD** | **累積淨報酬** | Calmar | 年換手 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, st in m["portable_alpha_levels"].items():
        veto_n = st["n_candidates"] - st["n_trades"]
        lines.append(
            f"| `{k}` | {st['n_trades']} ({veto_n}) | {st['win_rate']*100:.1f}% | {st['profit_factor']:.2f} | "
            f"{st['gross_sharpe']:.3f} | **{st['net_sharpe']:.3f}** | **{st['net_ann_ret']*100:+.2f}%** | "
            f"{st['net_ann_vol']*100:.2f}% | **{st['net_mdd']*100:.2f}%** | **{st['net_cum_ret']*100:+.2f}%** | "
            f"{st['net_calmar']:.2f} | {st['ann_turnover']:.2f}x |"
        )

    lines.extend(
        [
            "",
            "## 二、各單一模型／風控元件邊際貢獻拆解（Portable Alpha，10+2 bps）",
            "",
            "| 元件測試組 | 筆數 | 勝率 | 扣費後 Sharpe | 年化淨報酬 | 最大回撤 MDD | 累積淨報酬 | Calmar |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for k, st in m["portable_alpha_marginal"].items():
        lines.append(
            f"| `{k}` | {st['n_trades']} | {st['win_rate']*100:.1f}% | **{st['net_sharpe']:.3f}** | "
            f"{st['net_ann_ret']*100:+.2f}% | {st['net_mdd']*100:.2f}% | {st['net_cum_ret']*100:+.2f}% | {st['net_calmar']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 三、純多頭主動增強策略（Long-Only vs. S&P 500 同期基準，單邊 10 bps，現金 0%）",
            "",
            "| 策略 | 扣費後 Sharpe | 年化淨報酬 | 年化波動 | 最大回撤 MDD | 累積淨報酬 | Calmar | 相對 S&P 500 IR |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    spx = m["spx_benchmark"]
    lines.append(
        f"| `S&P 500 Buy&Hold` | {spx['sharpe']:.3f} | {spx['ann_return']*100:+.2f}% | "
        f"{spx['ann_vol']*100:.2f}% | {spx['max_drawdown']*100:.2f}% | {spx['cum_return']*100:+.2f}% | {spx['calmar']:.2f} | — |"
    )
    for k, st in m["long_only_levels"].items():
        lines.append(
            f"| `{k}` | **{st['net_sharpe']:.3f}** | **{st['net_ann_ret']*100:+.2f}%** | "
            f"{st['net_ann_vol']*100:.2f}% | **{st['net_mdd']*100:.2f}%** | **{st['net_cum_ret']*100:+.2f}%** | "
            f"{st['net_calmar']:.2f} | {st.get('info_ratio_vs_spx', 0.0):+.3f} |"
        )

    lines.extend(
        [
            "",
            "## 四、分年度壓力測試（Level 0 純量價 vs. Level 3 三引擎旗艦）",
            "",
            "| 日曆年 | `L0` 淨報酬 | `L0` Sharpe | `L0` MDD | **`L3` 淨報酬** | **`L3` Sharpe** | **`L3` MDD** |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in m["yearly_comparison"]:
        lines.append(
            f"| {r['year']} | {r['l0_net_ret']*100:+.2f}% | {r['l0_net_sharpe']:+.2f} | {r['l0_net_mdd']*100:.2f}% | "
            f"**{r['l3_net_ret']*100:+.2f}%** | **{r['l3_net_sharpe']:+.2f}** | **{r['l3_net_mdd']*100:.2f}%** |"
        )

    lines.extend(
        [
            "",
            "## 五、交易成本與對沖方式敏感度測試（Level 3 三引擎旗艦）",
            "",
            "| 情境 | 扣費後 Sharpe | 年化淨報酬 | 最大回撤 MDD | 累積淨報酬 | 勝率 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for cname, st in m["cost_sensitivity_l3"].items():
        lines.append(
            f"| `{cname}` | **{st['net_sharpe']:.3f}** | {st['net_ann_ret']*100:+.2f}% | "
            f"{st['net_mdd']*100:.2f}% | {st['net_cum_ret']*100:+.2f}% | {st['win_rate']*100:.1f}% |"
        )
    bh = m["beta_hedge_l3"]
    lines.append(
        f"| `beta_neutral_10+2bps` | **{bh['net_sharpe']:.3f}** | {bh['net_ann_ret']*100:+.2f}% | "
        f"{bh['net_mdd']*100:.2f}% | {bh['net_cum_ret']*100:+.2f}% | {bh['win_rate']*100:.1f}% |"
    )

    va = m["veto_audit_l3"]
    lines.extend(
        [
            "",
            "## 六、5 日避雷與語義紅燈攔截品質稽核（Level 3）",
            "",
            f"- **攔截筆數**：`{va['n_vetoed_total']}` 筆候選強股遭紅燈攔截",
            f"- **遭攔截組事後表現**：平均 20d 超額報酬 `{va['vetoed_mean_excess_ret_20d']*100:+.2f}%`、平均 20d 年化波動 **`{va['vetoed_mean_rv_20d']*100:.1f}%`**",
            f"- **放行進場組事後表現**：平均 20d 超額報酬 **`{va['passed_mean_excess_ret_20d']*100:+.2f}%`**、平均 20d 年化波動 **`{va['passed_mean_rv_20d']*100:.1f}%`**",
        ]
    )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run_stage6_backtest()
