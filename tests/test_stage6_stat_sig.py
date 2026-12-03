"""Stage 6 統計顯著性檢定函式單元測試（Newey-West, Lo Sharpe, DSR, Ledoit-Wolf, DM, DeLong）。"""

from __future__ import annotations

import importlib

import numpy as np
from sklearn.metrics import roc_auc_score

stat_mod = importlib.import_module("src.16_stage6_stat_significance")


def test_newey_west_and_lo_sharpe_handle_white_noise_and_ar1() -> None:
    """驗證白雜訊不誤判顯著，且強正自相關序列之 NW / Lo HAC 標準誤嚴格大於 OLS / IID。"""
    rng = np.random.default_rng(123)
    # 1. 獨立零均值白雜訊（不應顯著）
    wn = rng.normal(0.0, 0.01, size=1500)
    nw_wn = stat_mod.newey_west_mean_test(wn, lags=20)
    lo_wn = stat_mod.lo_sharpe_test(wn, lags=20)
    assert nw_wn["p_two_sided"] > 0.05
    assert lo_wn["p_two_sided"] > 0.05

    # 2. 正均值 + AR(1) 正自相關（phi=0.6）：HAC SE 必須顯著大於 OLS / IID SE，且仍檢出強訊號
    eps = rng.normal(0.0, 0.008, size=1500)
    ar1 = np.zeros(1500, dtype=np.float64)
    for t in range(1, 1500):
        ar1[t] = 0.60 * ar1[t - 1] + eps[t]
    ar1 += 0.0030
    nw_ar = stat_mod.newey_west_mean_test(ar1, lags=20)
    lo_ar = stat_mod.lo_sharpe_test(ar1, lags=20)
    assert nw_ar["se_nw"] > nw_ar["se_ols"] * 1.3
    assert lo_ar["se_lo_hac"] > lo_ar["se_iid"] * 1.2
    assert nw_ar["p_one_sided"] < 0.01
    assert lo_ar["p_one_sided"] < 0.01


def test_dsr_monotonic_in_trials_and_ledoit_wolf_detects_known_gap() -> None:
    """驗證 DSR 隨多重檢定次數單調遞減，且 Ledoit-Wolf 能穩定檢出顯著 Sharpe 差距且可重現。"""
    rng = np.random.default_rng(77)
    r_base = rng.normal(0.0002, 0.01, size=1500)
    r_better = r_base + rng.normal(0.0010, 0.004, size=1500)  # 明確高出約 1.0+ 年化 Sharpe

    dsr_10 = stat_mod.deflated_sharpe_ratio(r_better, n_trials=10)
    dsr_40 = stat_mod.deflated_sharpe_ratio(r_better, n_trials=40)
    assert dsr_10["dsr_null_prob"] > dsr_40["dsr_null_prob"]
    assert dsr_10["psr_prob"] > 0.99

    lw1 = stat_mod.ledoit_wolf_sharpe_diff_test(r_better, r_base, n_boot=600, block_len=20, lags=20, seed=42)
    lw2 = stat_mod.ledoit_wolf_sharpe_diff_test(r_better, r_base, n_boot=600, block_len=20, lags=20, seed=42)
    assert lw1 == lw2, "固定隨機種子必須完全可重現"
    assert lw1["delta_sr"] > 0.5
    assert lw1["p_two_sided"] < 0.01

    # 兩組相同分佈零差異之雜訊不應顯著
    lw_null = stat_mod.ledoit_wolf_sharpe_diff_test(r_base, r_base + rng.normal(0.0, 0.005, size=1500), n_boot=400, seed=42)
    assert lw_null["p_two_sided"] > 0.05


def test_diebold_mariano_and_delong_detect_superior_volatility_model() -> None:
    """驗證 Diebold-Mariano (QLIKE) 與 DeLong (AUC) 可精準辨識較優波動率模型。"""
    rng = np.random.default_rng(2025)
    n = 1200
    true_rv = np.exp(rng.normal(np.log(0.25), 0.45, size=n))
    pred_good = np.clip(true_rv * np.exp(rng.normal(0.0, 0.15, size=n)), 0.05, 3.0)
    pred_bad = np.clip(true_rv * np.exp(rng.normal(0.0, 0.45, size=n)), 0.05, 3.0)
    dates = [f"2020-{(i // 200) + 1:02d}-{(i % 25) + 1:02d}" for i in range(n)]

    dm = stat_mod.diebold_mariano_qlike_test(true_rv, pred_good, pred_bad, dates, lags=5)
    assert dm["qlike_new"] < dm["qlike_base"]
    assert dm["dm_t"] < -3.0
    assert dm["p_one_sided_lower_loss"] < 0.01

    y_bin = (true_rv >= np.quantile(true_rv, 0.80)).astype(int)
    dl = stat_mod.delong_paired_auc_test(y_bin, pred_good, pred_bad)
    assert abs(dl["auc_new"] - roc_auc_score(y_bin, pred_good)) < 1e-4
    assert abs(dl["auc_base"] - roc_auc_score(y_bin, pred_bad)) < 1e-4
    assert dl["delta_auc"] > 0.05
    assert dl["p_two_sided"] < 0.001


def test_tbill_caliber_identity_and_capm_beta_recovery() -> None:
    """驗證 T-Bill 雙口徑資金恆等式與 CAPM NW 迴歸精準還原已知 Alpha/Beta。"""
    rf = np.full(10, 0.0002)
    r_rf0 = np.full(10, 0.0010)
    # Long-Only 40% 曝險：60% 閒置現金賺 T-Bill，超額報酬 = r_rf0 - 0.40 * rf
    tot_lo, exc_lo = stat_mod.apply_tbill_caliber(r_rf0, np.full(10, 0.40), rf)
    assert np.allclose(tot_lo, r_rf0 + 0.60 * rf)
    assert np.allclose(exc_lo, r_rf0 - 0.40 * rf)
    # Dollar-Neutral 0% 淨美元曝險：超額報酬恆等於 r_rf0
    tot_dn, exc_dn = stat_mod.apply_tbill_caliber(r_rf0, np.zeros(10), rf)
    assert np.allclose(tot_dn, r_rf0 + rf)
    assert np.allclose(exc_dn, r_rf0)

    rng = np.random.default_rng(99)
    mkt = rng.normal(0.0004, 0.012, size=1000)
    port = 0.0005 + 0.30 * mkt + rng.normal(0.0, 0.005, size=1000)
    capm = stat_mod.capm_regression_nw(port, mkt, lags=10)
    assert abs(capm["beta"] - 0.30) < 0.05
    assert capm["alpha_ann"] > 0.08
    assert capm["alpha_p_two_sided"] < 0.01
