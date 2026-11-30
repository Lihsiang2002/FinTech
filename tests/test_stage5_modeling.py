"""Stage 5 Walk-Forward Purge Gap、視窗內前處理、因果訊號與回測扣費之單元測試。"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

wf_mod = importlib.import_module("src.07_train_walkforward")
bt_mod = importlib.import_module("src.08_backtest_and_explain")


def test_assert_no_leakage_columns_blocks_keys_and_labels() -> None:
    """驗證鍵值或 label_* 欄位混入特徵清單時立即拋錯。"""
    wf_mod.assert_no_leakage_columns(["pre_rv_20d", "optimism_score"])
    with pytest.raises(ValueError, match="特徵洩漏"):
        wf_mod.assert_no_leakage_columns(["pre_rv_20d", "event_id"])
    with pytest.raises(ValueError, match="特徵洩漏"):
        wf_mod.assert_no_leakage_columns(["pre_rv_20d", "label_excess_ret_20d"])
    with pytest.raises(ValueError, match="特徵洩漏"):
        wf_mod.assert_no_leakage_columns(["label_future_custom"])


def test_generate_walkforward_folds_enforces_strict_purge_gap() -> None:
    """驗證跨年出場（post_20d_date >= test_min_entry）與早財年（FY2020 發生於 2019）皆依日曆年嚴格切分。"""
    df = pd.DataFrame(
        [
            {"event_id": "E1", "year": 2018, "event_trading_date": "2018-10-15", "post_20d_date": "2018-11-12"},
            # 此筆雖為 2018 年，但 20 日出場日落在 2019-01-22 >= 2019 首筆進場日 2019-01-15，必須被淨空排除！
            {"event_id": "E2_OVERLAP", "year": 2018, "event_trading_date": "2018-12-20", "post_20d_date": "2019-01-22"},
            {"event_id": "E3_TEST", "year": 2019, "event_trading_date": "2019-01-15", "post_20d_date": "2019-02-13"},
            # 早財年公司：會計年度 year=2020，但實際交易日落在 2019-05-20 -> 必須歸類至日曆 2019 測試折！
            {"event_id": "E4_EARLY_FY", "year": 2020, "event_trading_date": "2019-05-20", "post_20d_date": "2019-06-18"},
        ]
    )
    folds = wf_mod.generate_walkforward_folds(df, horizon_days=20, test_years=(2019,))
    assert len(folds) == 1
    f = folds[0]
    train_ids = set(df.iloc[f.train_idx]["event_id"])
    test_ids = set(df.iloc[f.test_idx]["event_id"])
    assert train_ids == {"E1"}
    assert "E2_OVERLAP" not in train_ids
    assert test_ids == {"E3_TEST", "E4_EARLY_FY"}
    assert f.train_max_exit_date < f.test_min_entry_date


def test_generate_walkforward_folds_5d_purge_gap() -> None:
    """驗證 5 日預測視窗之硬性 Purge Gap 僅排除 post_5d_date >= test_min_entry 之重疊樣本。"""
    df = pd.DataFrame(
        [
            {"event_id": "E1_OK", "year": 2018, "event_trading_date": "2018-12-20", "post_5d_date": "2018-12-28"},
            {"event_id": "E2_OVERLAP_5D", "year": 2018, "event_trading_date": "2018-12-31", "post_5d_date": "2019-01-08"},
            {"event_id": "E3_TEST", "year": 2019, "event_trading_date": "2019-01-07", "post_5d_date": "2019-01-14"},
        ]
    )
    folds = wf_mod.generate_walkforward_folds(df, horizon_days=5, test_years=(2019,))
    assert len(folds) == 1
    f = folds[0]
    assert set(df.iloc[f.train_idx]["event_id"]) == {"E1_OK"}
    assert set(df.iloc[f.test_idx]["event_id"]) == {"E3_TEST"}
    assert f.train_max_exit_date < f.test_min_entry_date


def test_in_window_preprocessor_fits_strictly_on_train_only() -> None:
    """驗證 Winsorize、Scaler 與 Embedding SVD 完全僅由訓練視窗決定，不受測試極端值污染。"""
    rng = np.random.default_rng(7)
    X_tr = pd.DataFrame({"f1": rng.normal(0, 1, 60), "f2": rng.normal(10, 2, 60)})
    X_te = pd.DataFrame({"f1": [1e6, -1e6, 0.5], "f2": [10.0, 10.0, np.nan]})
    prep_tr = rng.normal(0, 1, (60, 16)).astype(np.float32)
    qa_tr = rng.normal(0, 1, (60, 16)).astype(np.float32)
    prep_te = rng.normal(0, 1, (3, 16)).astype(np.float32)
    qa_te = rng.normal(0, 1, (3, 16)).astype(np.float32)

    pre = wf_mod.InWindowPreprocessor(use_embed_svd=True, n_svd=3)
    X_tr_tree, X_tr_lin = pre.fit_transform(X_tr, prep_tr, qa_tr)
    saved_upper = pre.upper_.copy()
    saved_mean = pre.scaler_.mean_.copy()

    X_te_tree, X_te_lin = pre.transform(X_te, prep_te, qa_te)
    # 轉換測試集後，前處理器內部參數絕不可變動
    assert np.array_equal(pre.upper_, saved_upper)
    assert np.array_equal(pre.scaler_.mean_, saved_mean)
    # 測試集 1e6 極端值必被訓練集上界截斷，且維度 = 2 + 3 + 3 = 8
    assert X_tr_tree.shape == (60, 8)
    assert X_te_tree.shape == (3, 8)
    assert X_te_tree[0, 0] <= saved_upper[0] + 1e-9
    assert np.isfinite(X_te_lin).all()


def test_assign_causal_signals_never_peeks_future() -> None:
    """驗證修改未來日期的預測分數時，過去日期的交易訊號與分位數 100% 不變。"""
    dates = pd.bdate_range("2019-01-02", periods=60).strftime("%Y-%m-%d")
    rng = np.random.default_rng(123)
    base = pd.DataFrame(
        {
            "event_id": [f"E{i}" for i in range(60)],
            "event_trading_date": dates,
            "score": rng.normal(0, 1, 60),
            "vol": rng.uniform(0.15, 0.45, 60),
        }
    )
    mutated = base.copy()
    # 大幅竄改第 45 筆之後的未來分數
    mutated.loc[45:, "score"] = 999.0
    mutated.loc[45:, "vol"] = 999.0

    s1 = bt_mod.assign_causal_signals(base, "score", "vol", min_history=20)
    s2 = bt_mod.assign_causal_signals(mutated, "score", "vol", min_history=20)
    assert np.array_equal(s1.loc[:44, "signal"].to_numpy(), s2.loc[:44, "signal"].to_numpy())
    assert np.array_equal(s1.loc[:44, "vol_scale"].to_numpy(), s2.loc[:44, "vol_scale"].to_numpy())


def test_qlike_and_equity_metrics_and_backtest_cost_deduction() -> None:
    """驗證 QLIKE 損失、MDD 公式與單筆回測扣費（10 bps 單邊 = 20 bps 來回）精確無誤。"""
    rv = np.array([0.20, 0.30, 0.50])
    assert pytest.approx(bt_mod.compute_qlike_loss(rv, rv), abs=1e-12) == 0.0
    assert bt_mod.compute_qlike_loss(rv, rv * 0.5) > 0.0

    # 測試已知回撤序列：+10% -> -20% -> +5% => MDD 精確為 -20%
    eq_m = bt_mod.compute_equity_metrics(pd.Series([0.0, 0.10, -0.20, 0.05, 0.02]))
    assert pytest.approx(eq_m["max_drawdown"], rel=1e-9) == -0.20

    # 測試單筆 Long 交易在零報酬市場下：0 bps 淨報酬 = 0%，10 bps 單邊（min_denom=10, side_mult=1.0 -> 權重 0.1）來回扣 0.1 * 20bps = -2 bps
    dates = pd.bdate_range("2020-01-02", periods=30).strftime("%Y-%m-%d")
    ex_mat = pd.DataFrame({"AAA": np.zeros(30)}, index=dates)
    sig_df = pd.DataFrame(
        [
            {
                "event_id": "AAA_1",
                "symbol": "AAA",
                "event_trading_date": dates[0],
                "post_10d_date": dates[10],
                "signal": 1,
                "vol_scale": 1.0,
                "label_excess_ret_10d": 0.0,
            }
        ]
    )
    d0, st0 = bt_mod.simulate_daily_pead_backtest(
        sig_df, ex_mat, horizon_days=10, mode="long_only", cost_bps_one_way=0.0, label_col="label_excess_ret_10d"
    )
    d10, st10 = bt_mod.simulate_daily_pead_backtest(
        sig_df, ex_mat, horizon_days=10, mode="long_only", cost_bps_one_way=10.0, label_col="label_excess_ret_10d"
    )
    assert pytest.approx(st0["net_cum_ret"], abs=1e-12) == 0.0
    # 權重 w = 1/10 = 0.1，單邊 10 bps = 0.001，進出場各扣 0.0001 -> 累積約 -0.0002
    assert pytest.approx(st10["net_cum_ret"], abs=1e-5) == -0.0002


def test_5d_ablation_close_only_exclusion_and_inner_tscv() -> None:
    """驗證 5d Open(t=0) 嚴格排除所有事件日收盤特徵，且視窗內時序 CV 選優運作無誤。"""
    exp5_mod = importlib.import_module("src.11_train_eval_5d_models")
    cols_close = exp5_mod.resolve_5d_ablation_features("S3_full_5d", exclude_close_only=False)
    cols_open = exp5_mod.resolve_5d_ablation_features("S3_full_5d", exclude_close_only=True)

    # Close(t=0) 特徵必須存在於 cols_close，但嚴格自 cols_open 消失
    for close_feat in ("event_day_ret", "event_day_hl_range", "event_day_abs_gap", "gap_x_tone_drop", "event_range_x_amb"):
        assert close_feat in cols_close
        assert close_feat not in cols_open
    # 事前 5d 特徵必須在 Open(t=0) 保留
    for pre_feat in ("pre_rv_5d", "pre_hl_range_5d", "amb_x_rv5"):
        assert pre_feat in cols_open

    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, (120, 6))
    y = 0.4 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0, 0.5, 120)
    m_r, best_a = exp5_mod.fit_select_ridge_ts(X, y, (1.0, 50.0, 500.0), n_splits=3)
    m_e, en_a, en_l1, nnz = exp5_mod.fit_select_elasticnet_ts(X, y, (0.01, 0.1), (0.5,), n_splits=3)
    assert best_a in (1.0, 50.0, 500.0)
    assert en_a in (0.01, 0.1) and en_l1 == 0.5
    assert 0 <= nnz <= 6
    assert m_r.predict(X[:3]).shape == (3,)
    assert m_e.predict(X[:3]).shape == (3,)


def test_20d_shortvol_ablation_feature_isolation() -> None:
    """驗證 20d 納入短週期波動特徵組之防洩漏與 Open(t=0) 嚴格隔離。"""
    sv_mod = importlib.import_module("src.12_eval_20d_shortvol_and_plots")
    v0_close = sv_mod.resolve_20d_sv_features("V0_quant_20d_sv", exclude_close_only=False)
    v3_close = sv_mod.resolve_20d_sv_features("V3_full_20d_sv", exclude_close_only=False)
    v3_open = sv_mod.resolve_20d_sv_features("V3_full_20d_sv", exclude_close_only=True)
    assert "pre_hl_range_5d" in v0_close and "event_day_hl_range" in v0_close
    assert "optimism_score" not in v0_close
    assert "event_range_x_amb" in v3_close and "event_range_x_amb" not in v3_open
    assert "pre_hl_range_5d" in v3_open and "amb_x_rv5" in v3_open
