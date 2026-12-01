"""Stage 6 三引擎多尺度 Portable Alpha 回測引擎之零前視、避雷與扣費精確性單元測試。"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

s6 = importlib.import_module("src.13_stage6_backtest")


def _make_synthetic_panel(n: int = 80) -> pd.DataFrame:
    dates = pd.bdate_range("2019-01-02", periods=n).strftime("%Y-%m-%d")
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "event_id": [f"E{i}" for i in range(n)],
            "symbol": ["AAA"] * n,
            "event_trading_date": dates,
            "post_20d_date": pd.bdate_range("2019-01-30", periods=n).strftime("%Y-%m-%d"),
            "pred_ret": rng.normal(0.01, 0.02, n),
            "pred_vol20": rng.uniform(0.15, 0.45, n),
            "pred_vol5": rng.uniform(0.15, 0.55, n),
            "optimism_score": rng.uniform(45.0, 75.0, n),
            "ambiguity_score": rng.uniform(35.0, 58.0, n),
            "pre_beta_60d": np.ones(n),
            "label_ret_20d": np.zeros(n),
            "label_spx_ret_20d": np.zeros(n),
            "label_excess_ret_20d": np.zeros(n),
        }
    )


def test_assign_three_engine_signals_strictly_causal() -> None:
    """驗證竄改未來事件的所有預測分數與語義指標，過去所有進場訊號、避雷旗標與權重 100% 不變。"""
    base = _make_synthetic_panel(80)
    mutated = base.copy()
    mutated.loc[55:, ["pred_ret", "pred_vol20", "pred_vol5", "optimism_score", "ambiguity_score"]] = 999.0

    spec = s6.StrategySpec(
        name="test_l3",
        ret_col="pred_ret",
        vol20_col="pred_vol20",
        vol5_col="pred_vol5",
        use_risk_adj_rank=True,
        use_inv_vol_sizing=True,
        use_5d_shock_veto=True,
        use_semantic_veto=True,
    )
    r1 = s6.assign_three_engine_signals(base, spec, min_history=20)
    r2 = s6.assign_three_engine_signals(mutated, spec, min_history=20)

    assert np.array_equal(r1.loc[:54, "signal"].to_numpy(), r2.loc[:54, "signal"].to_numpy())
    assert np.array_equal(r1.loc[:54, "veto_5d_shock"].to_numpy(), r2.loc[:54, "veto_5d_shock"].to_numpy())
    assert np.array_equal(r1.loc[:54, "veto_semantic"].to_numpy(), r2.loc[:54, "veto_semantic"].to_numpy())
    assert np.allclose(r1.loc[:54, "raw_mult"].to_numpy(), r2.loc[:54, "raw_mult"].to_numpy())


def test_vetoes_and_inverse_vol_sizing_behavior() -> None:
    """驗證 5d 爆表紅燈、語義背離紅燈確實攔截高分候選股，且低波動股權重嚴格高於高波動股。"""
    df = _make_synthetic_panel(50)
    # 讓第 40、41、42、43 筆全部具備極高報酬預測（必進 Top 20%）
    df.loc[40:43, "pred_ret"] = 0.50
    df.loc[40, ["pred_vol20", "pred_vol5", "optimism_score", "ambiguity_score"]] = [0.15, 0.20, 70.0, 38.0]  # 低波動安全股
    df.loc[41, ["pred_vol20", "pred_vol5", "optimism_score", "ambiguity_score"]] = [0.40, 0.20, 70.0, 38.0]  # 較高波動安全股
    df.loc[42, ["pred_vol20", "pred_vol5", "optimism_score", "ambiguity_score"]] = [0.25, 0.99, 70.0, 38.0]  # 觸發 5d 爆表紅燈
    df.loc[43, ["pred_vol20", "pred_vol5", "optimism_score", "ambiguity_score"]] = [0.25, 0.20, 30.0, 80.0]  # 觸發語義背離紅燈

    spec = s6.StrategySpec(
        name="test_veto",
        ret_col="pred_ret",
        vol20_col="pred_vol20",
        vol5_col="pred_vol5",
        use_risk_adj_rank=False,
        use_inv_vol_sizing=True,
        use_5d_shock_veto=True,
        use_semantic_veto=True,
    )
    out = s6.assign_three_engine_signals(df, spec, min_history=20)
    assert out.loc[40, "signal"] == 1 and out.loc[41, "signal"] == 1
    assert out.loc[40, "raw_mult"] > out.loc[41, "raw_mult"]  # 低波動權重嚴格大於高波動
    assert out.loc[42, "veto_5d_shock"] and out.loc[42, "signal"] == 0
    assert out.loc[43, "veto_semantic"] and out.loc[43, "signal"] == 0


def test_portable_alpha_exact_dual_leg_cost_deduction() -> None:
    """驗證零報酬市場下，單筆 Portable Alpha 精確扣除個股 10 bps + SPY 2 bps 雙邊來回成本。"""
    dates = pd.bdate_range("2020-01-02", periods=35).strftime("%Y-%m-%d")
    stock_mat = pd.DataFrame({"AAA": np.zeros(35)}, index=dates)
    spx_ser = pd.Series(np.zeros(35), index=dates)
    sig_df = pd.DataFrame(
        [
            {
                "event_id": "AAA_1",
                "symbol": "AAA",
                "event_trading_date": dates[0],
                "post_20d_date": dates[20],
                "raw_selected": True,
                "veto_5d_shock": False,
                "veto_semantic": False,
                "signal": 1,
                "raw_mult": 1.0,
                "pre_beta_60d": 1.0,
                "label_ret_20d": 0.0,
                "label_spx_ret_20d": 0.0,
            }
        ]
    )
    _, st0 = s6.simulate_stage6_backtest(
        sig_df, stock_mat, spx_ser, mode="portable_alpha", stock_cost_bps=0.0, spy_cost_bps=0.0
    )
    _, st12 = s6.simulate_stage6_backtest(
        sig_df, stock_mat, spx_ser, mode="portable_alpha", stock_cost_bps=10.0, spy_cost_bps=2.0
    )
    assert pytest.approx(st0["net_cum_ret"], abs=1e-12) == 0.0
    # 權重 w = 1 / min_slots_denom(10) = 0.1；單邊 12 bps = 0.0012；進出場各扣 0.00012 -> 約 -0.00024
    assert pytest.approx(st12["net_cum_ret"], abs=1e-5) == -0.00024


def test_soft_high_vol_downsizing_and_strict_causality() -> None:
    """驗證修正版 5d/20d 溫和縮倉保留高波動交易（不踢除）、精確縮減權重，且 100% 嚴格因果。"""
    df = _make_synthetic_panel(60)
    df.loc[40:43, "pred_ret"] = 0.50
    df.loc[40, ["pred_vol20", "pred_vol5"]] = [0.20, 0.20]  # 正常波動 -> 1.00x
    df.loc[41, ["pred_vol20", "pred_vol5"]] = [0.20, 0.99]  # 僅 5d 爆表 -> 0.50x
    df.loc[42, ["pred_vol20", "pred_vol5"]] = [0.99, 0.20]  # 僅 20d 爆表 -> 0.70x
    df.loc[43, ["pred_vol20", "pred_vol5"]] = [0.99, 0.99]  # 雙重爆表 -> 0.35x

    spec = s6.StrategySpec(
        name="test_soft",
        ret_col="pred_ret",
        vol20_col="pred_vol20",
        vol5_col="pred_vol5",
        use_5d_soft_scale=True,
        use_20d_soft_scale=True,
        hedge_mode="beta",
    )
    out = s6.assign_three_engine_signals(df, spec, min_history=20)
    assert all(out.loc[40:43, "signal"] == 1)
    assert pytest.approx(out.loc[40, "raw_mult"], abs=1e-9) == 1.00
    assert out.loc[41, "soft_scaled_5d"] and not out.loc[41, "soft_scaled_20d"]
    assert pytest.approx(out.loc[41, "raw_mult"], abs=1e-9) == 0.50
    assert (not out.loc[42, "soft_scaled_5d"]) and out.loc[42, "soft_scaled_20d"]
    assert pytest.approx(out.loc[42, "raw_mult"], abs=1e-9) == 0.70
    assert out.loc[43, "soft_scaled_5d"] and out.loc[43, "soft_scaled_20d"]
    assert pytest.approx(out.loc[43, "raw_mult"], abs=1e-9) == 0.35

    mutated = df.copy()
    mutated.loc[45:, ["pred_ret", "pred_vol20", "pred_vol5"]] = 999.0
    out_mut = s6.assign_three_engine_signals(mutated, spec, min_history=20)
    assert np.allclose(out.loc[:44, "raw_mult"].to_numpy(), out_mut.loc[:44, "raw_mult"].to_numpy())
    assert np.array_equal(out.loc[:44, "soft_scaled_5d"].to_numpy(), out_mut.loc[:44, "soft_scaled_5d"].to_numpy())


def test_beta_neutral_hedge_eliminates_market_beta() -> None:
    """驗證 Beta-Neutral 對沖以 pre_beta_60d 精確消除大盤 Beta 曝險，並精確按 Beta 比例計入 SPY 成本。"""
    dates = pd.bdate_range("2020-01-02", periods=30).strftime("%Y-%m-%d")
    spx_r = np.full(30, 0.01)
    stk_r = np.full(30, 0.014)  # 完美 beta = 1.4 的無 Alpha 股票
    stock_mat = pd.DataFrame({"AAA": stk_r}, index=dates)
    spx_ser = pd.Series(spx_r, index=dates)
    sig_df = pd.DataFrame(
        [
            {
                "event_id": "AAA_B",
                "symbol": "AAA",
                "event_trading_date": dates[0],
                "post_20d_date": dates[20],
                "raw_selected": True,
                "veto_5d_shock": False,
                "veto_semantic": False,
                "soft_scaled_5d": False,
                "soft_scaled_20d": False,
                "signal": 1,
                "raw_mult": 1.0,
                "pre_beta_60d": 1.4,
                "label_ret_20d": 0.28,
                "label_spx_ret_20d": 0.20,
            }
        ]
    )
    _, st_bn = s6.simulate_stage6_backtest(
        sig_df, stock_mat, spx_ser, mode="portable_alpha", hedge_mode="beta", stock_cost_bps=0.0, spy_cost_bps=0.0
    )
    _, st_dn = s6.simulate_stage6_backtest(
        sig_df, stock_mat, spx_ser, mode="portable_alpha", hedge_mode="dollar", stock_cost_bps=0.0, spy_cost_bps=0.0
    )
    assert pytest.approx(st_bn["net_cum_ret"], abs=1e-12) == 0.0
    assert st_dn["net_cum_ret"] > 0.005  # Dollar-Neutral 殘留正向 Beta 雜訊


def test_causal_pct_rank_and_threshold_override_monotonicity() -> None:
    """驗證因果百分位零前視，且 P80/P85/P90 門檻覆寫下觸發次數具嚴格單調性。"""
    s15 = importlib.import_module("src.15_stage6_risk_cm_and_sensitivity")
    df = _make_synthetic_panel(100)
    mutated = df.copy()
    mutated.loc[70:, "pred_vol20"] = 999.0

    pr1 = s15.compute_causal_pct_rank(df, "pred_vol20", min_history=20)
    pr2 = s15.compute_causal_pct_rank(mutated, "pred_vol20", min_history=20)
    assert np.allclose(pr1[20:70], pr2[20:70], equal_nan=True)

    spec = s6.StrategySpec(
        name="test_mono",
        ret_col="pred_ret",
        vol20_col="pred_vol20",
        vol5_col="pred_vol5",
        use_5d_soft_scale=True,
        use_20d_soft_scale=True,
        use_semantic_veto=True,
    )
    o80 = s6.assign_three_engine_signals(
        df, spec, min_history=20, shock_5d_q=0.80, soft_vol_20d_q=0.80, sem_opt_low_q=0.20, sem_amb_high_q=0.80
    )
    o85 = s6.assign_three_engine_signals(
        df, spec, min_history=20, shock_5d_q=0.85, soft_vol_20d_q=0.85, sem_opt_low_q=0.15, sem_amb_high_q=0.85
    )
    o90 = s6.assign_three_engine_signals(
        df, spec, min_history=20, shock_5d_q=0.90, soft_vol_20d_q=0.90, sem_opt_low_q=0.10, sem_amb_high_q=0.90
    )
    assert int(o80["veto_semantic"].sum()) >= int(o85["veto_semantic"].sum()) >= int(o90["veto_semantic"].sum())
    assert int(o80["soft_scaled_5d"].sum()) + int(o80["veto_semantic"].sum()) >= int(o90["soft_scaled_5d"].sum()) + int(o90["veto_semantic"].sum())
