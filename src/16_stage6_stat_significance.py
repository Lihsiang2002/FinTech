"""Stage 6 統計顯著性驗證與公平基準對照實驗主模組（Pre-Registered, Zero P-Hacking）。

嚴格遵守 AGENTS.md 與 stage6_stat_significance_plan.md：
1. 所有統計參數（seed=42, Newey-West lags=20, Block Bootstrap B=5000/b=20, DSR N=22）
   事前鎖定於 src/config.py (STAT_CFG)，零事後調參、零挑選性報告。
2. 同時呈現雙無風險利率口徑：
   - 口徑 1：R_f = 0%（閒置現金 0%）
   - 口徑 2：真實 3M 美債殖利率 ^IRX（閒置現金依 T-Bill 計息，計算真實 Excess Sharpe 與 CAPM Alpha）
3. 執行四大新對照實驗（A: 公平純量價 LO_R4_M0；B: 風險對齊大盤 SPY_VolTarget_12pct / SPY_Fixed_41pct；
   C: ^IRX 雙口徑；D: 無執行時間差 Open(t=0) 進場）與三大評審防禦診斷。
"""

from __future__ import annotations

import argparse
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import confusion_matrix, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    CLOSE_ONLY_FEATURE_GROUPS,
    FEATURE_GROUPS,
    MODEL_CFG,
    MODEL_DATASET_PATH,
    OOS_PREDICTIONS_20D_SV_PATH,
    OOS_PREDICTIONS_5D_PATH,
    OOS_PREDICTIONS_PATH,
    QUANT_CFG,
    RAW_MACRO_INDEX_PATH,
    RAW_MARKET_OHLCV_PATH,
    RAW_RISK_FREE_IRX_PATH,
    STAGE5_FIGURES_DIR,
    STAGE6_METRICS_JSON,
    STAGE6_STAT_SIG_JSON,
    STAGE6_STAT_SIG_MD,
    STAT_CFG,
    STRAT_CFG,
    ensure_project_dirs,
)
from src.io_utils import atomic_write_parquet

s6 = importlib.import_module("src.13_stage6_backtest")
cm_mod = importlib.import_module("src.15_stage6_risk_cm_and_sensitivity")
wf_mod = importlib.import_module("src.07_train_walkforward")
bt_mod = importlib.import_module("src.08_backtest_and_explain")


# ==================== 1. 核心計量與統計檢定函式（純函式，可單元測試） ====================
def _bartlett_hac_cov(u: np.ndarray, lags: int) -> np.ndarray:
    """計算矩陣 u (T x k) 之 Newey-West Bartlett 核長短期共變異數矩陣 (1/T) * S。"""
    arr = np.asarray(u, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    t_len = arr.shape[0]
    eff_lags = max(0, min(int(lags), t_len - 1))
    s_mat = arr.T @ arr
    for lag in range(1, eff_lags + 1):
        w = 1.0 - lag / (eff_lags + 1.0)
        gamma = arr[lag:].T @ arr[:-lag]
        s_mat = s_mat + w * (gamma + gamma.T)
    return s_mat / float(t_len)


def newey_west_mean_test(
    x: Sequence[float],
    lags: int = STAT_CFG.newey_west_lags,
    annualize_factor: float = float(QUANT_CFG.trading_days_per_year),
) -> Dict[str, float]:
    """Newey-West (1987) HAC 均值檢定（修正重疊持有序列相關）。"""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    t_len = len(arr)
    if t_len < 5:
        raise ValueError(f"樣本數過少（T={t_len}），無法執行 Newey-West 檢定。")
    mu = float(np.mean(arr))
    e = arr - mu
    lrv = float(_bartlett_hac_cov(e, lags)[0, 0])
    # Bartlett 核理論上半正定，仍加極小下限防止數值誤差
    se_nw = float(np.sqrt(max(lrv, 1e-24) / t_len))
    se_ols = float(np.std(arr, ddof=1) / np.sqrt(t_len))
    t_stat = float(mu / se_nw) if se_nw > 1e-18 else 0.0
    df = max(t_len - 1, 1)
    p_two = float(2.0 * stats.t.sf(abs(t_stat), df=df))
    p_one = float(stats.t.sf(t_stat, df=df))
    return {
        "n": int(t_len),
        "mean": round(mu, 7),
        "ann_mean": round(mu * annualize_factor, 5),
        "se_nw": round(se_nw, 7),
        "se_ols": round(se_ols, 7),
        "t_stat": round(t_stat, 4),
        "p_two_sided": round(p_two, 6),
        "p_one_sided": round(p_one, 6),
    }


def newey_west_ols(
    y: Sequence[float],
    X: np.ndarray,
    lags: int = STAT_CFG.newey_west_lags,
) -> Dict[str, Any]:
    """含 Newey-West HAC 標準誤之線性迴歸估計。"""
    yv = np.asarray(y, dtype=np.float64)
    xm = np.asarray(X, dtype=np.float64)
    if xm.ndim == 1:
        xm = xm[:, None]
    t_len, k = xm.shape
    xtx_inv = np.linalg.inv(xm.T @ xm)
    beta = xtx_inv @ (xm.T @ yv)
    resid = yv - xm @ beta
    u = xm * resid[:, None]
    s_mat = _bartlett_hac_cov(u, lags) * float(t_len)
    dof_adj = float(t_len) / max(float(t_len - k), 1.0)
    cov_beta = dof_adj * (xtx_inv @ s_mat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov_beta), 1e-24))
    t_stats = beta / se
    df = max(t_len - k, 1)
    p_two = 2.0 * stats.t.sf(np.abs(t_stats), df=df)
    p_one_pos = stats.t.sf(t_stats, df=df)
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 0.0
    return {
        "beta": beta,
        "se": se,
        "t_stats": t_stats,
        "p_two_sided": p_two,
        "p_one_sided_pos": p_one_pos,
        "r2": r2,
    }


def capm_regression_nw(
    port_excess: Sequence[float],
    mkt_excess: Sequence[float],
    lags: int = STAT_CFG.newey_west_lags,
) -> Dict[str, float]:
    """CAPM Jensen's Alpha 與市場 Beta 中性化檢定（Newey-West HAC SE）。"""
    y = np.asarray(port_excess, dtype=np.float64)
    m = np.asarray(mkt_excess, dtype=np.float64)
    X = np.column_stack([np.ones_like(m), m])
    res = newey_west_ols(y, X, lags=lags)
    ann = float(QUANT_CFG.trading_days_per_year)
    return {
        "alpha_daily": round(float(res["beta"][0]), 7),
        "alpha_ann": round(float(res["beta"][0]) * ann, 5),
        "alpha_se_ann": round(float(res["se"][0]) * ann, 5),
        "alpha_t": round(float(res["t_stats"][0]), 4),
        "alpha_p_two_sided": round(float(res["p_two_sided"][0]), 6),
        "alpha_p_one_sided": round(float(res["p_one_sided_pos"][0]), 6),
        "beta": round(float(res["beta"][1]), 4),
        "beta_se": round(float(res["se"][1]), 4),
        "beta_t_vs_zero": round(float(res["t_stats"][1]), 4),
        "beta_p_vs_zero": round(float(res["p_two_sided"][1]), 6),
        "r2": round(float(res["r2"]), 4),
    }


def lo_sharpe_test(
    r: Sequence[float],
    lags: int = STAT_CFG.newey_west_lags,
) -> Dict[str, float]:
    """Lo (2002) GMM/HAC 序列相關與非對稱調整之 Sharpe Ratio 標準誤與檢定。"""
    arr = np.asarray(r, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    t_len = len(arr)
    ann = float(QUANT_CFG.trading_days_per_year)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return {
            "sharpe_ann": 0.0,
            "se_iid": 0.0,
            "se_lo_hac": 0.0,
            "t_lo": 0.0,
            "p_two_sided": 1.0,
            "p_one_sided": 0.5,
        }
    sr_d = mu / sd
    sr_ann = sr_d * np.sqrt(ann)
    var_r = sd**2
    # Lo (2002) GMM 兩動差條件 g_t = [r_t - mu, (r_t - mu)^2 - sigma^2]
    g = np.column_stack([arr - mu, (arr - mu) ** 2 - var_r])
    sigma_hac = _bartlett_hac_cov(g, lags)
    grad = np.array([1.0 / sd, -mu / (2.0 * (sd**3))], dtype=np.float64)
    v_sr_d = float(grad @ sigma_hac @ grad)
    se_lo_ann = float(np.sqrt(max(v_sr_d, 1e-24) * ann / t_len))
    se_iid_ann = float(np.sqrt((1.0 + 0.5 * (sr_d**2)) * ann / t_len))
    t_lo = float(sr_ann / se_lo_ann) if se_lo_ann > 1e-18 else 0.0
    p_two = float(2.0 * stats.norm.sf(abs(t_lo)))
    p_one = float(stats.norm.sf(t_lo))
    return {
        "sharpe_ann": round(float(sr_ann), 4),
        "se_iid": round(se_iid_ann, 4),
        "se_lo_hac": round(se_lo_ann, 4),
        "t_lo": round(t_lo, 4),
        "p_two_sided": round(p_two, 6),
        "p_one_sided": round(p_one, 6),
    }


def _circular_block_indices(
    t_len: int,
    block_len: int,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """產生 (n_boot, t_len) 循環區塊重抽樣索引矩陣（保留時間序列相關結構）。"""
    b = max(1, min(int(block_len), t_len))
    n_blocks = int(np.ceil(t_len / float(b)))
    starts = rng.integers(0, t_len, size=(n_boot, n_blocks))
    offsets = np.arange(b, dtype=np.int64)
    idx = (starts[:, :, None] + offsets[None, None, :]) % t_len
    return idx.reshape(n_boot, n_blocks * b)[:, :t_len]


def block_bootstrap_sharpe_ci(
    r: Sequence[float],
    n_boot: int = STAT_CFG.bootstrap_iters,
    block_len: int = STAT_CFG.bootstrap_block_len,
    seed: int = STAT_CFG.random_seed,
) -> Dict[str, float]:
    """Circular Block Bootstrap Sharpe Ratio 95% 信賴區間。"""
    arr = np.asarray(r, dtype=np.float64)
    t_len = len(arr)
    ann_sqrt = float(np.sqrt(QUANT_CFG.trading_days_per_year))
    obs_sr = float(np.mean(arr) / np.std(arr, ddof=1) * ann_sqrt) if np.std(arr, ddof=1) > 1e-12 else 0.0

    rng = np.random.default_rng(seed)
    idx = _circular_block_indices(t_len, block_len, n_boot, rng)
    samp = arr[idx]
    means = samp.mean(axis=1)
    stds = samp.std(axis=1, ddof=1)
    boot_srs = np.where(stds > 1e-12, means / stds * ann_sqrt, 0.0)
    ci_lo, ci_hi = np.quantile(boot_srs, [0.025, 0.975])
    return {
        "sharpe_ann": round(obs_sr, 4),
        "boot_se": round(float(np.std(boot_srs, ddof=1)), 4),
        "ci_95_low": round(float(ci_lo), 4),
        "ci_95_high": round(float(ci_hi), 4),
        "p_boot_gt_zero": round(float(np.mean(boot_srs > 0.0)), 4),
    }


def deflated_sharpe_ratio(
    r: Sequence[float],
    n_trials: int = STAT_CFG.dsr_n_trials,
    trial_sr_var_daily: Optional[float] = None,
) -> Dict[str, float]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio（多重檢定與偏態/峰態校正）。"""
    arr = np.asarray(r, dtype=np.float64)
    t_len = len(arr)
    ann_sqrt = float(np.sqrt(QUANT_CFG.trading_days_per_year))
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    sr_d = mu / sd if sd > 1e-12 else 0.0
    skew = float(stats.skew(arr, bias=False))
    kurt_pearson = float(stats.kurtosis(arr, fisher=False, bias=False))  # 常態 = 3.0

    # Probabilistic Sharpe Ratio (PSR, benchmark SR* = 0)
    denom = float(np.sqrt(max(1.0 - skew * sr_d + ((kurt_pearson - 1.0) / 4.0) * (sr_d**2), 1e-12)))
    psr = float(stats.norm.cdf((sr_d * np.sqrt(max(t_len - 1, 1))) / denom))

    # Expected Maximum Sharpe Ratio under null across n_trials
    euler_gamma = 0.5772156649015329
    if n_trials <= 1:
        z_max = 0.0
    else:
        z_max = (1.0 - euler_gamma) * float(stats.norm.ppf(1.0 - 1.0 / n_trials)) + euler_gamma * float(
            stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        )

    # 理論獨立零均值基準變異數 V[SR_d] = 1/(T-1)（另若提供實證策略池變異數則同步報告）
    null_var_d = 1.0 / max(t_len - 1, 1)
    sr_star_null_d = float(np.sqrt(null_var_d) * z_max)
    dsr_null = float(stats.norm.cdf(((sr_d - sr_star_null_d) * np.sqrt(max(t_len - 1, 1))) / denom))

    out: Dict[str, float] = {
        "n_trials": int(n_trials),
        "sharpe_ann": round(float(sr_d * ann_sqrt), 4),
        "skew": round(skew, 4),
        "kurtosis_pearson": round(kurt_pearson, 4),
        "psr_prob": round(psr, 5),
        "sr_star_null_ann": round(float(sr_star_null_d * ann_sqrt), 4),
        "dsr_null_prob": round(dsr_null, 5),
    }
    if trial_sr_var_daily is not None and trial_sr_var_daily > 0.0:
        sr_star_emp_d = float(np.sqrt(trial_sr_var_daily) * z_max)
        dsr_emp = float(stats.norm.cdf(((sr_d - sr_star_emp_d) * np.sqrt(max(t_len - 1, 1))) / denom))
        out["sr_star_empirical_ann"] = round(float(sr_star_emp_d * ann_sqrt), 4)
        out["dsr_empirical_prob"] = round(dsr_emp, 5)
    return out


def _sharpe_diff_gmm_se(r1: np.ndarray, r2: np.ndarray, lags: int) -> float:
    """Ledoit & Wolf (2008) 兩策略 Sharpe 差值之 HAC GMM 標準誤（年化尺度）。"""
    t_len = len(r1)
    ann_sqrt = float(np.sqrt(QUANT_CFG.trading_days_per_year))
    m1, m2 = float(np.mean(r1)), float(np.mean(r2))
    s1, s2 = float(np.std(r1, ddof=1)), float(np.std(r2, ddof=1))
    if s1 <= 1e-12 or s2 <= 1e-12:
        return 1e-9
    v1, v2 = s1**2, s2**2
    g = np.column_stack([r1 - m1, r2 - m2, (r1 - m1) ** 2 - v1, (r2 - m2) ** 2 - v2])
    psi = _bartlett_hac_cov(g, lags)
    grad = np.array([1.0 / s1, -1.0 / s2, -m1 / (2.0 * (s1**3)), m2 / (2.0 * (s2**3))], dtype=np.float64)
    var_d = float(grad @ psi @ grad)
    return float(np.sqrt(max(var_d, 1e-24) / t_len) * ann_sqrt)


def ledoit_wolf_sharpe_diff_test(
    r1: Sequence[float],
    r2: Sequence[float],
    n_boot: int = STAT_CFG.bootstrap_iters,
    block_len: int = STAT_CFG.bootstrap_block_len,
    lags: int = STAT_CFG.newey_west_lags,
    seed: int = STAT_CFG.random_seed,
) -> Dict[str, float]:
    """Ledoit & Wolf (2008) 學生化循環區塊重抽樣 Sharpe Ratio 差值檢定（r1 - r2）。"""
    a1 = np.asarray(r1, dtype=np.float64)
    a2 = np.asarray(r2, dtype=np.float64)
    assert len(a1) == len(a2) and len(a1) >= 20, "兩策略序列長度必須一致且 >= 20"
    t_len = len(a1)
    ann_sqrt = float(np.sqrt(QUANT_CFG.trading_days_per_year))

    sr1 = float(np.mean(a1) / np.std(a1, ddof=1) * ann_sqrt)
    sr2 = float(np.mean(a2) / np.std(a2, ddof=1) * ann_sqrt)
    delta_hat = sr1 - sr2
    se_hat = _sharpe_diff_gmm_se(a1, a2, lags=lags)
    d_obs = abs(delta_hat) / max(se_hat, 1e-12)
    t_signed = delta_hat / max(se_hat, 1e-12)

    rng = np.random.default_rng(seed)
    b = max(1, min(int(block_len), t_len))
    n_blocks = int(np.ceil(t_len / float(b)))
    eff_len = n_blocks * b
    starts = rng.integers(0, t_len, size=(n_boot, n_blocks))
    offsets = np.arange(b, dtype=np.int64)
    idx_full = (starts[:, :, None] + offsets[None, None, :]) % t_len  # (B, n_blocks, b)
    idx = idx_full.reshape(n_boot, eff_len)[:, :t_len]

    s1_b = a1[idx]
    s2_b = a2[idx]
    m1_b = s1_b.mean(axis=1)
    m2_b = s2_b.mean(axis=1)
    sd1_b = s1_b.std(axis=1, ddof=1)
    sd2_b = s2_b.std(axis=1, ddof=1)
    delta_b = (m1_b / np.maximum(sd1_b, 1e-12) - m2_b / np.maximum(sd2_b, 1e-12)) * ann_sqrt

    # Ledoit & Wolf (2008) Eq. 6：在每個重抽樣樣本的區塊結構上計算學生化標準誤 s*_b
    # 以區塊總和估計區塊間獨立共變異數，分批計算以控制記憶體用量
    n_full_blocks = t_len // b
    t_trim = n_full_blocks * b
    se_b = np.empty(n_boot, dtype=np.float64)
    batch_sz = 250
    for st in range(0, n_boot, batch_sz):
        ed = min(st + batch_sz, n_boot)
        x1 = s1_b[st:ed, :t_trim]
        x2 = s2_b[st:ed, :t_trim]
        mu1 = m1_b[st:ed, None]
        mu2 = m2_b[st:ed, None]
        sg1 = np.maximum(sd1_b[st:ed, None], 1e-12)
        sg2 = np.maximum(sd2_b[st:ed, None], 1e-12)

        # 單點線性化影響函式 phi_t = grad' g_t
        e1 = x1 - mu1
        e2 = x2 - mu2
        phi = (
            e1 / sg1
            - e2 / sg2
            - (mu1 / (2.0 * (sg1**3))) * (e1**2 - sg1**2)
            + (mu2 / (2.0 * (sg2**3))) * (e2**2 - sg2**2)
        )  # (batch, t_trim)
        # 區塊加總（獨立區塊變異數估計）
        blk_sum = phi.reshape(ed - st, n_full_blocks, b).sum(axis=2)  # (batch, n_full_blocks)
        psi_b = np.mean(blk_sum**2, axis=1) / float(b)
        se_b[st:ed] = np.sqrt(np.maximum(psi_b, 1e-24) / float(t_trim)) * ann_sqrt

    t_star_abs = np.abs(delta_b - delta_hat) / np.maximum(se_b, 1e-12)
    t_star_signed = (delta_b - delta_hat) / np.maximum(se_b, 1e-12)
    p_two = float((1.0 + np.sum(t_star_abs >= d_obs)) / (n_boot + 1.0))
    p_one = float((1.0 + np.sum(t_star_signed >= t_signed)) / (n_boot + 1.0))
    ci_lo, ci_hi = np.quantile(delta_b, [0.025, 0.975])
    corr = float(np.corrcoef(a1, a2)[0, 1])

    return {
        "sr1": round(sr1, 4),
        "sr2": round(sr2, 4),
        "delta_sr": round(delta_hat, 4),
        "corr": round(corr, 4),
        "hac_se": round(se_hat, 4),
        "student_t": round(t_signed, 4),
        "p_two_sided": round(p_two, 6),
        "p_one_sided": round(p_one, 6),
        "boot_ci_95_low": round(float(ci_lo), 4),
        "boot_ci_95_high": round(float(ci_hi), 4),
    }


def _max_drawdown_matrix(ret_mat: np.ndarray) -> np.ndarray:
    """向量化計算 (B, T) 日報酬矩陣之最大回撤（負值）。"""
    eq = np.cumprod(1.0 + ret_mat, axis=1)
    peak = np.maximum.accumulate(eq, axis=1)
    dd = eq / np.maximum(peak, 1e-12) - 1.0
    return dd.min(axis=1)


def block_bootstrap_mdd_diff(
    r1: Sequence[float],
    r2: Sequence[float],
    n_boot: int = STAT_CFG.bootstrap_iters,
    block_len: int = STAT_CFG.bootstrap_block_len,
    seed: int = STAT_CFG.random_seed,
) -> Dict[str, float]:
    """配對 Circular Block Bootstrap 最大回撤改善檢定（delta_mdd = MDD_1 - MDD_2 > 0 代表策略 1 回撤更淺）。"""
    a1 = np.asarray(r1, dtype=np.float64)
    a2 = np.asarray(r2, dtype=np.float64)
    obs_mdd1 = float(_max_drawdown_matrix(a1[None, :])[0])
    obs_mdd2 = float(_max_drawdown_matrix(a2[None, :])[0])
    obs_diff = obs_mdd1 - obs_mdd2

    rng = np.random.default_rng(seed)
    idx = _circular_block_indices(len(a1), block_len, n_boot, rng)
    mdd1_b = _max_drawdown_matrix(a1[idx])
    mdd2_b = _max_drawdown_matrix(a2[idx])
    diff_b = mdd1_b - mdd2_b
    ci_lo, ci_hi = np.quantile(diff_b, [0.025, 0.975])
    # 單尾檢定：策略 1 之回撤顯著淺於策略 2（diff_b > 0）
    p_one = float((1.0 + np.sum(diff_b <= 0.0)) / (n_boot + 1.0))
    return {
        "mdd1": round(obs_mdd1, 5),
        "mdd2": round(obs_mdd2, 5),
        "mdd_improvement": round(obs_diff, 5),
        "ci_95_low": round(float(ci_lo), 5),
        "ci_95_high": round(float(ci_hi), 5),
        "p_one_sided_shallower": round(p_one, 6),
    }


def date_clustered_mean_test(
    values: Sequence[float],
    clusters: Sequence[Any],
) -> Dict[str, float]:
    """Date-Clustered 標準誤均值 t 檢定（處理同日多場法說會橫斷面相關性）。"""
    v = np.asarray(values, dtype=np.float64)
    c = pd.Series(clusters).astype(str).to_numpy()
    mask = np.isfinite(v)
    v, c = v[mask], c[mask]
    n = len(v)
    mu = float(np.mean(v))
    resid = v - mu
    df_tmp = pd.DataFrame({"c": c, "r": resid})
    cl_sums = df_tmp.groupby("c", sort=False)["r"].sum().to_numpy(dtype=np.float64)
    g = len(cl_sums)
    dof_adj = float(g) / max(float(g - 1), 1.0)
    var_mu = dof_adj * float(np.sum(cl_sums**2)) / float(n**2)
    se = float(np.sqrt(max(var_mu, 1e-24)))
    t_stat = float(mu / se) if se > 1e-18 else 0.0
    p_two = float(2.0 * stats.t.sf(abs(t_stat), df=max(g - 1, 1)))
    p_one = float(stats.t.sf(t_stat, df=max(g - 1, 1)))
    return {
        "n": int(n),
        "n_clusters": int(g),
        "mean": round(mu, 6),
        "se_cluster": round(se, 6),
        "t_stat": round(t_stat, 4),
        "p_two_sided": round(p_two, 6),
        "p_one_sided": round(p_one, 6),
    }


def diebold_mariano_qlike_test(
    realized_rv: Sequence[float],
    pred_rv_new: Sequence[float],
    pred_rv_base: Sequence[float],
    dates: Sequence[str],
    lags: int,
) -> Dict[str, float]:
    """Diebold-Mariano (1995) 波動率 QLIKE 損失差值檢定（日層級聚合＋HAC SE，處理同日聚集與多日重疊）。"""
    rv = np.asarray(realized_rv, dtype=np.float64)
    p_new = np.asarray(pred_rv_new, dtype=np.float64)
    p_base = np.asarray(pred_rv_base, dtype=np.float64)
    r2 = np.clip(rv**2, 1e-8, None)
    l_new = r2 / np.clip(p_new**2, 1e-8, None) - np.log(r2 / np.clip(p_new**2, 1e-8, None)) - 1.0
    l_base = r2 / np.clip(p_base**2, 1e-8, None) - np.log(r2 / np.clip(p_base**2, 1e-8, None)) - 1.0
    d_ev = l_new - l_base  # < 0 代表新模型 QLIKE 損失顯著更低（更好）

    # 依事件日加總中心化誤差以同時修正同日橫斷面聚集與跨日重疊自相關
    mean_d = float(np.mean(d_ev))
    df_d = pd.DataFrame({"date": pd.Series(dates).astype(str), "e": d_ev - mean_d})
    daily_sum = df_d.groupby("date", sort=True)["e"].sum().to_numpy(dtype=np.float64)
    t_days = len(daily_sum)
    eff_lags = max(0, min(int(lags), t_days - 1))
    s_hac = float(np.sum(daily_sum**2))
    for lag in range(1, eff_lags + 1):
        w = 1.0 - lag / (eff_lags + 1.0)
        s_hac += 2.0 * w * float(np.sum(daily_sum[lag:] * daily_sum[:-lag]))
    var_mean = max(s_hac, 1e-24) / float(len(d_ev) ** 2)
    se = float(np.sqrt(var_mean))
    dm_t = float(mean_d / se) if se > 1e-18 else 0.0
    p_two = float(2.0 * stats.norm.sf(abs(dm_t)))
    # 單尾：H1: QLIKE_new < QLIKE_base（dm_t < 0）
    p_one_better = float(stats.norm.cdf(dm_t))
    return {
        "n_events": int(len(d_ev)),
        "n_dates": int(t_days),
        "qlike_new": round(float(np.mean(l_new)), 5),
        "qlike_base": round(float(np.mean(l_base)), 5),
        "qlike_diff": round(mean_d, 5),
        "se_hac": round(se, 5),
        "dm_t": round(dm_t, 4),
        "p_two_sided": round(p_two, 6),
        "p_one_sided_lower_loss": round(p_one_better, 6),
    }


def _delong_structural_components(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Sun & Xu (2014) 精確 O(N log N) DeLong 結構分量計算。"""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    m, n = len(pos), len(neg)
    all_s = np.concatenate([pos, neg])
    ranks_all = stats.rankdata(all_s, method="average")
    ranks_pos = stats.rankdata(pos, method="average")
    ranks_neg = stats.rankdata(neg, method="average")
    v10 = (ranks_all[:m] - ranks_pos) / float(n)
    v01 = 1.0 - (ranks_all[m:] - ranks_neg) / float(m)
    auc = float(np.mean(v10))
    return auc, v10, v01


def delong_paired_auc_test(
    y_true: Sequence[int],
    score_new: Sequence[float],
    score_base: Sequence[float],
) -> Dict[str, float]:
    """DeLong et al. (1988) 配對 ROC-AUC 差值精確漸近檢定（AUC_new - AUC_base）。"""
    yt = np.asarray(y_true, dtype=int)
    s_new = np.asarray(score_new, dtype=np.float64)
    s_base = np.asarray(score_base, dtype=np.float64)
    auc1, v10_1, v01_1 = _delong_structural_components(yt, s_new)
    auc2, v10_2, v01_2 = _delong_structural_components(yt, s_base)
    m, n = len(v10_1), len(v01_1)
    s10 = np.cov(np.vstack([v10_1, v10_2]), ddof=1)
    s01 = np.cov(np.vstack([v01_1, v01_2]), ddof=1)
    cov = s10 / float(m) + s01 / float(n)
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    se = float(np.sqrt(max(var_diff, 1e-24)))
    diff = auc1 - auc2
    z = float(diff / se) if se > 1e-18 else 0.0
    p_two = float(2.0 * stats.norm.sf(abs(z)))
    p_one = float(stats.norm.sf(z))
    return {
        "auc_new": round(auc1, 5),
        "auc_base": round(auc2, 5),
        "delta_auc": round(diff, 5),
        "se_delong": round(se, 5),
        "z_stat": round(z, 4),
        "p_two_sided": round(p_two, 6),
        "p_one_sided_higher": round(p_one, 6),
        "ci_95_low": round(diff - 1.959964 * se, 5),
        "ci_95_high": round(diff + 1.959964 * se, 5),
    }


def compute_sharpe_diff_mde(
    corr: float,
    n_days: int,
    empirical_se: Optional[float] = None,
    alpha: float = STAT_CFG.power_alpha,
    power: float = STAT_CFG.power_target,
) -> Dict[str, float]:
    """統計檢定力分析：計算在 T 年、相關係數 rho 下，達 5% 雙尾顯著與 80% 檢定力所需之最小 Sharpe 差（MDE）。"""
    t_years = float(n_days) / float(QUANT_CFG.trading_days_per_year)
    z_a = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_b = float(stats.norm.ppf(power))
    se_theo = float(np.sqrt(max(2.0 * (1.0 - corr), 1e-9) / max(t_years, 1e-6)))
    out = {
        "n_years": round(t_years, 2),
        "corr": round(float(corr), 4),
        "se_theoretical": round(se_theo, 4),
        "min_diff_p05_theo": round(z_a * se_theo, 4),
        "mde_power80_theo": round((z_a + z_b) * se_theo, 4),
    }
    if empirical_se is not None:
        out["se_empirical_hac"] = round(float(empirical_se), 4)
        out["min_diff_p05_emp"] = round(z_a * float(empirical_se), 4)
        out["mde_power80_emp"] = round((z_a + z_b) * float(empirical_se), 4)
    return out


# ==================== 2. 新實驗 C：擷取並對齊 ^IRX 3M T-Bill 日無風險利率 ====================
def fetch_irx_raw_parquet(out_path: Path = RAW_RISK_FREE_IRX_PATH, force: bool = False) -> pd.DataFrame:
    """從 yfinance 下載 ^IRX（13 週美債殖利率 %）並原子寫入 data/01_raw/risk_free_irx_raw.parquet。"""
    if out_path.exists() and not force:
        return pq.read_table(out_path).to_pandas()

    import yfinance as yf

    df_raw = yf.download(
        STAT_CFG.irx_ticker,
        start=STAT_CFG.irx_start_date,
        end=STAT_CFG.irx_end_date,
        auto_adjust=False,
        progress=False,
    )
    if df_raw is None or len(df_raw) == 0:
        raise RuntimeError(f"無法從 yfinance 下載 {STAT_CFG.irx_ticker} 資料！")

    if isinstance(df_raw.columns, pd.MultiIndex):
        close_s = df_raw["Close"].iloc[:, 0]
    else:
        close_s = df_raw["Close"]

    out_df = pd.DataFrame(
        {
            "date": pd.to_datetime(close_s.index).strftime("%Y-%m-%d"),
            "symbol": STAT_CFG.irx_ticker,
            "irx_yield_pct": close_s.to_numpy(dtype=np.float64),
        }
    ).dropna(subset=["irx_yield_pct"]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    assert len(out_df) >= 1500, f"^IRX 筆數異常過少：{len(out_df)}"
    atomic_write_parquet(out_df, out_path)
    return out_df


def build_causal_daily_rf_series(sim_dates: Sequence[str], irx_df: pd.DataFrame) -> pd.Series:
    """嚴格因果對齊日無風險利率：r_{f,t} = IRX_{t-1} / (100 * 252)（僅前向填補，絕無前視）。"""
    s = irx_df.set_index("date")["irx_yield_pct"].astype(float).sort_index()
    all_idx = sorted(set(s.index).union(set(sim_dates)))
    s_aligned = s.reindex(all_idx).ffill()
    # 嚴格事前：t 日使用 t-1 收盤之年化殖利率
    rf_daily = (s_aligned.shift(1) / (100.0 * float(QUANT_CFG.trading_days_per_year))).reindex(sim_dates)
    assert rf_daily.isna().sum() == 0, f"^IRX 對齊後出現缺失值：{rf_daily.isna().sum()}"
    return rf_daily


def apply_tbill_caliber(
    net_ret_rf0: np.ndarray,
    net_dollar_exp: np.ndarray,
    rf_daily: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """口徑 2（真實 3M T-Bill）：閒置現金 (1 - net_dollar_exp) 計息，回傳 (total_ret, excess_ret)。

    數學恆等驗證：
    - Total Return  = net_ret_rf0 + (1 - net_dollar_exp) * rf_daily
    - Excess Return = Total Return - rf_daily = net_ret_rf0 - net_dollar_exp * rf_daily
    （Long-Only: net_dollar_exp = 股票曝險；Dollar-Neutral: 0；Beta-Neutral: sum(w*(1-h))；S&P 500: 1.0）
    """
    tot_ret = net_ret_rf0 + (1.0 - net_dollar_exp) * rf_daily
    exc_ret = net_ret_rf0 - net_dollar_exp * rf_daily
    return tot_ret, exc_ret


# ==================== 3. 產出全策略日頻面板（既有 22 組 + 新實驗 A / B / Overlay） ====================
def simulate_spy_vol_target(
    spx_ret: np.ndarray,
    target_vol: float = STRAT_CFG.target_vol_long_only,
    lookback: int = STRAT_CFG.vol_target_lookback_days,
    min_scale: float = STRAT_CFG.vol_target_min_scale,
    cost_bps_one_way: float = STAT_CFG.spy_vt_cost_bps_one_way,
) -> Tuple[np.ndarray, np.ndarray]:
    """新實驗 B-1：對 S&P 500 套用與 LO_R4 完全相同之因果 20 日 12% 目標波動縮放與調倉扣費。"""
    n = len(spx_ret)
    ann_sqrt = float(np.sqrt(QUANT_CFG.trading_days_per_year))
    cost_rate = cost_bps_one_way / 10_000.0
    net_arr = np.zeros(n, dtype=np.float64)
    exp_arr = np.ones(n, dtype=np.float64)
    prev_scale = 1.0
    for i in range(n):
        if i >= lookback:
            real_v = float(np.std(spx_ret[i - lookback : i], ddof=1) * ann_sqrt)
            cur_scale = float(np.clip(target_vol / real_v, min_scale, 1.0)) if real_v > 1e-6 else 1.0
        else:
            cur_scale = 1.0
        rebal_cost = abs(cur_scale - prev_scale) * cost_rate if i > 0 else cur_scale * cost_rate
        net_arr[i] = cur_scale * spx_ret[i] - rebal_cost
        exp_arr[i] = cur_scale
        prev_scale = cur_scale
    return net_arr, exp_arr


def build_all_strategy_daily_panel() -> Dict[str, Any]:
    """重算 Stage 6 全 22 組策略 + 新實驗 A/B + Overlay 日頻淨報酬，並對照 JSON 執行 Fail-Fast 驗算。"""
    panel = s6.load_stage6_oos_panel()
    ohlcv_df = pq.read_table(RAW_MARKET_OHLCV_PATH).to_pandas()
    macro_df = pq.read_table(RAW_MACRO_INDEX_PATH).to_pandas()
    stock_ret_mat, spx_ret_series = s6.build_daily_return_panels(ohlcv_df, macro_df)

    # 1. 重建原版 + 修正版全 22 組策略規格（與 src/13_stage6_backtest.py 100% 一致）
    all_runs: List[Tuple[str, str, Any]] = [
        # 原版 4 階 PA + LO（8 組）
        ("PA_L0_M0_Quant", "portable_alpha", s6.StrategySpec("L0_M0_Quant", "pred_ret20_M0_quant_base_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol")),
        ("LO_L0_M0_Quant", "long_only", s6.StrategySpec("L0_M0_Quant", "pred_ret20_M0_quant_base_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol")),
        ("PA_L1_M3_Multimodal", "portable_alpha", s6.StrategySpec("L1_M3_Multimodal", "pred_ret20_M3_full_multimodal_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol")),
        ("LO_L1_M3_Multimodal", "long_only", s6.StrategySpec("L1_M3_Multimodal", "pred_ret20_M3_full_multimodal_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol")),
        ("PA_L2_Plus_20d_V3", "portable_alpha", s6.StrategySpec("L2_Plus_20d_V3", "pred_ret20_M3_full_multimodal_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_risk_adj_rank=True, use_inv_vol_sizing=True)),
        ("LO_L2_Plus_20d_V3", "long_only", s6.StrategySpec("L2_Plus_20d_V3", "pred_ret20_M3_full_multimodal_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_risk_adj_rank=True, use_inv_vol_sizing=True)),
        ("PA_L3_Full_3Engine", "portable_alpha", s6.StrategySpec("L3_Full_3Engine", "pred_ret20_M3_full_multimodal_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_risk_adj_rank=True, use_inv_vol_sizing=True, use_5d_shock_veto=True, use_semantic_veto=True, use_vol_targeting=True)),
        ("LO_L3_Full_3Engine", "long_only", s6.StrategySpec("L3_Full_3Engine", "pred_ret20_M3_full_multimodal_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_risk_adj_rank=True, use_inv_vol_sizing=True, use_5d_shock_veto=True, use_semantic_veto=True, use_vol_targeting=True)),
        # 邊際對照（6 組，取主要 5 組 + L1b_M2）
        ("PA_L1b_M2_Embed", "portable_alpha", s6.StrategySpec("L1b_M2_Embed", "pred_ret20_M2_plus_embed_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol")),
        ("PA_L2a_RiskAdjOnly", "portable_alpha", s6.StrategySpec("L2a_RiskAdjOnly", "pred_ret20_M3_full_multimodal_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_risk_adj_rank=True)),
        ("PA_L2b_InvVolOnly", "portable_alpha", s6.StrategySpec("L2b_InvVolOnly", "pred_ret20_M3_full_multimodal_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_inv_vol_sizing=True)),
        ("PA_L3a_5dVetoOnly", "portable_alpha", s6.StrategySpec("L3a_5dVetoOnly", "pred_ret20_M3_full_multimodal_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_risk_adj_rank=True, use_inv_vol_sizing=True, use_5d_shock_veto=True)),
        ("PA_L3b_SemVetoOnly", "portable_alpha", s6.StrategySpec("L3b_SemVetoOnly", "pred_ret20_M3_full_multimodal_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_risk_adj_rank=True, use_inv_vol_sizing=True, use_semantic_veto=True)),
        # 修正版 Beta-Neutral（9 組）
        ("BN_L0_M0_Quant", "portable_alpha", s6.StrategySpec("BN_L0_M0_Quant", "pred_ret20_M0_quant_base_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", hedge_mode="beta")),
        ("BN_L1_M2_Embed", "portable_alpha", s6.StrategySpec("BN_L1_M2_Embed", "pred_ret20_M2_plus_embed_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", hedge_mode="beta")),
        ("BN_L1_M3_Multimodal", "portable_alpha", s6.StrategySpec("BN_L1_M3_Multimodal", "pred_ret20_M3_full_multimodal_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", hedge_mode="beta")),
        ("BN_R1_M2_Soft5d", "portable_alpha", s6.StrategySpec("BN_R1_M2_Soft5d", "pred_ret20_M2_plus_embed_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_5d_soft_scale=True, hedge_mode="beta")),
        ("BN_R2_M2_SoftDual", "portable_alpha", s6.StrategySpec("BN_R2_M2_SoftDual", "pred_ret20_M2_plus_embed_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_5d_soft_scale=True, use_20d_soft_scale=True, hedge_mode="beta")),
        ("BN_R3_M2_SoftDual_Sem", "portable_alpha", s6.StrategySpec("BN_R3_M2_SoftDual_Sem", "pred_ret20_M2_plus_embed_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_5d_soft_scale=True, use_20d_soft_scale=True, use_semantic_veto=True, hedge_mode="beta")),
        ("BN_R4_M2_FullRevised", "portable_alpha", s6.StrategySpec("BN_R4_M2_FullRevised", "pred_ret20_M2_plus_embed_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_5d_soft_scale=True, use_20d_soft_scale=True, use_semantic_veto=True, use_vol_targeting=True, hedge_mode="beta")),
        ("BN_R2_M3_SoftDual", "portable_alpha", s6.StrategySpec("BN_R2_M3_SoftDual", "pred_ret20_M3_full_multimodal_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_5d_soft_scale=True, use_20d_soft_scale=True, hedge_mode="beta")),
        ("BN_R4_M3_FullRevised", "portable_alpha", s6.StrategySpec("BN_R4_M3_FullRevised", "pred_ret20_M3_full_multimodal_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_5d_soft_scale=True, use_20d_soft_scale=True, use_semantic_veto=True, use_vol_targeting=True, hedge_mode="beta")),
        # 修正版 Long-Only（4 組）
        ("LO_L1_M2_Embed", "long_only", s6.StrategySpec("LO_L1_M2_Embed", "pred_ret20_M2_plus_embed_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", hedge_mode="beta")),
        ("LO_R2_M2_SoftDual", "long_only", s6.StrategySpec("LO_R2_M2_SoftDual", "pred_ret20_M2_plus_embed_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_5d_soft_scale=True, use_20d_soft_scale=True, hedge_mode="beta")),
        ("LO_R4_M2_FullRevised", "long_only", s6.StrategySpec("LO_R4_M2_FullRevised", "pred_ret20_M2_plus_embed_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_5d_soft_scale=True, use_20d_soft_scale=True, use_semantic_veto=True, use_vol_targeting=True, hedge_mode="beta")),
        ("LO_R4_M3_FullRevised", "long_only", s6.StrategySpec("LO_R4_M3_FullRevised", "pred_ret20_M3_full_multimodal_ridge", "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol", use_5d_soft_scale=True, use_20d_soft_scale=True, use_semantic_veto=True, use_vol_targeting=True, hedge_mode="beta")),
    ]

    # 新實驗 A：公平純多頭純量價基準（剝離 12% 目標波動紅利）
    new_exp_a_runs: List[Tuple[str, str, Any]] = [
        (
            "LO_R4_M0_QuantVolOnly",
            "long_only",
            s6.StrategySpec(
                "LO_R4_M0_QuantVolOnly",
                "pred_ret20_M0_quant_base_ridge",
                "p20vol_V0_quant_20d_sv_ridge_cv",
                "p5vol_S0_quant_5d_ridge_cv",
                use_5d_soft_scale=True,
                use_20d_soft_scale=True,
                use_semantic_veto=False,
                use_vol_targeting=True,
                hedge_mode="beta",
            ),
        ),
        (
            "LO_R4_M0_PlusSemVeto",
            "long_only",
            s6.StrategySpec(
                "LO_R4_M0_PlusSemVeto",
                "pred_ret20_M0_quant_base_ridge",
                "p20vol_V0_quant_20d_sv_ridge_cv",
                "p5vol_S0_quant_5d_ridge_cv",
                use_5d_soft_scale=True,
                use_20d_soft_scale=True,
                use_semantic_veto=True,
                use_vol_targeting=True,
                hedge_mode="beta",
            ),
        ),
    ]

    daily_map: Dict[str, pd.DataFrame] = {}
    stats_map: Dict[str, Dict[str, Any]] = {}
    sig_map: Dict[str, pd.DataFrame] = {}
    stage6_trial_daily_srs: List[float] = []

    for key, mode, spec in all_runs + new_exp_a_runs:
        sdf = s6.assign_three_engine_signals(panel, spec)
        ddf, st = s6.simulate_stage6_backtest(
            sdf,
            stock_ret_mat,
            spx_ret_series,
            mode=mode,
            hedge_mode=spec.hedge_mode,
            use_vol_targeting=spec.use_vol_targeting,
        )
        daily_map[key] = ddf
        stats_map[key] = st
        sig_map[key] = sdf
        if key not in ("LO_R4_M0_QuantVolOnly", "LO_R4_M0_PlusSemVeto"):
            nr = ddf["net_ret"].to_numpy(dtype=np.float64)
            sd = float(np.std(nr, ddof=1))
            stage6_trial_daily_srs.append(float(np.mean(nr) / sd) if sd > 1e-12 else 0.0)

    # Fail-Fast 驗算：確認主力雙冠軍與既有 stage6_backtest_metrics.json 誤差 < 1e-6
    ref_json = json.loads(STAGE6_METRICS_JSON.read_text(encoding="utf-8"))
    for k, ref_bucket in (
        ("LO_R4_M2_FullRevised", ref_json["long_only_revised"]["LO_R4_M2_FullRevised"]),
        ("BN_L1_M2_Embed", ref_json["revised_beta_neutral"]["BN_L1_M2_Embed"]),
    ):
        for mk in ("net_sharpe", "net_ann_ret", "net_mdd"):
            diff = abs(float(stats_map[k][mk]) - float(ref_bucket[mk]))
            assert diff < 1e-6, f"Fail-Fast 驗算失敗：{k}.{mk} 誤差 {diff}"

    sim_dates = daily_map["LO_R4_M2_FullRevised"]["date"].tolist()
    spx_ret = daily_map["LO_R4_M2_FullRevised"]["spx_ret"].to_numpy(dtype=np.float64)
    assert len(sim_dates) == 1614, f"交易日數異常：{len(sim_dates)}"
    for k, ddf in daily_map.items():
        assert ddf["date"].tolist() == sim_dates, f"{k} 日期索引未完全對齊！"
        assert np.all(np.isfinite(ddf["net_ret"].to_numpy(dtype=np.float64))), f"{k} 含 NaN/Inf！"

    # 新實驗 B：風險對齊大盤基準 SPY_VolTarget_12pct 與 SPY_Fixed_41pct
    spy_vt_ret, spy_vt_exp = simulate_spy_vol_target(spx_ret)
    lo_avg_exp = float(daily_map["LO_R4_M2_FullRevised"]["exposure"].mean())
    spy_fix_ret = lo_avg_exp * spx_ret
    spy_fix_exp = np.full(len(sim_dates), lo_avg_exp, dtype=np.float64)

    # Portable Alpha Overlay：100% SPX + 100% BN_L1_M2_Embed
    bn_l1_df = daily_map["BN_L1_M2_Embed"]
    overlay_ret = spx_ret + bn_l1_df["net_ret"].to_numpy(dtype=np.float64)
    overlay_net_exp = 1.0 + bn_l1_df["net_dollar_exposure"].to_numpy(dtype=np.float64)

    # 統一放入字典
    extra_series = {
        "SPX_BuyHold": (spx_ret, np.ones(len(sim_dates), dtype=np.float64)),
        "SPY_VolTarget_12pct": (spy_vt_ret, spy_vt_exp),
        "SPY_Fixed_41pct": (spy_fix_ret, spy_fix_exp),
        "Overlay_SPX_Plus_BN_L1": (overlay_ret, overlay_net_exp),
    }
    for ek, (er, eexp) in extra_series.items():
        daily_map[ek] = pd.DataFrame(
            {"date": sim_dates, "net_ret": er, "spx_ret": spx_ret, "exposure": eexp, "net_dollar_exposure": eexp}
        )
        m_ext = s6.compute_extended_equity_metrics(pd.Series(er), bench_ret=pd.Series(spx_ret))
        stats_map[ek] = {
            "net_sharpe": m_ext["sharpe"],
            "net_ann_ret": m_ext["ann_return"],
            "net_ann_vol": m_ext["ann_vol"],
            "net_mdd": m_ext["max_drawdown"],
            "net_calmar": m_ext["calmar"],
            "net_cum_ret": m_ext["cum_return"],
            "avg_exposure": round(float(np.mean(eexp)), 4),
            "info_ratio_vs_spx": m_ext.get("info_ratio_vs_spx", 0.0),
        }

    # 載入 ^IRX 並計算口徑 2（真實 3M T-Bill）
    irx_df = fetch_irx_raw_parquet()
    rf_daily = build_causal_daily_rf_series(sim_dates, irx_df).to_numpy(dtype=np.float64)

    return {
        "panel": panel,
        "sim_dates": sim_dates,
        "spx_ret": spx_ret,
        "rf_daily": rf_daily,
        "irx_ann_mean_pct": round(float(np.mean(rf_daily) * float(QUANT_CFG.trading_days_per_year) * 100.0), 3),
        "daily_map": daily_map,
        "stats_map": stats_map,
        "sig_map": sig_map,
        "trial_sr_var_daily": float(np.var(stage6_trial_daily_srs, ddof=1)),
        "n_reconstructed_trials": len(stage6_trial_daily_srs),
    }


# ==================== 4. 新實驗 D：Open(t=0) 無收盤特徵進場對照 ====================
def _train_open_only_models_and_ridge_coefs() -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """同時執行：
    1. Step 5.1：完整重現 20d M2_plus_embed L2-Ridge（Close 基準）7 折標準化係數穩定性分析；
    2. 新實驗 D：嚴格剔除所有 CLOSE_ONLY_FEATURE_GROUPS 重訓 Open(t=0) 版 M0/M2 報酬與 V3/S3 波動模型。
    """
    df = pq.read_table(MODEL_DATASET_PATH).to_pandas()
    df = df.sort_values(["event_trading_date", "event_id"]).reset_index(drop=True)
    prep_mat, qa_mat = wf_mod.load_aligned_embedding_matrices(df["event_id"].astype(str).tolist())
    folds_20 = wf_mod.generate_walkforward_folds(df, horizon_days=20)
    folds_5 = wf_mod.generate_walkforward_folds(df, horizon_days=5)

    # --- A. Step 5.1：20d M2_plus_embed L2-Ridge 7 折標準化特徵係數 ---
    m2_cols = wf_mod.resolve_ablation_features("M2_plus_embed", exclude_close_only=False)
    fold_coefs: List[np.ndarray] = []
    feat_names: List[str] = []
    for fold in folds_20:
        tr = fold.train_idx
        pre = wf_mod.InWindowPreprocessor(use_embed_svd=True)
        _, X_tr_lin = pre.fit_transform(df.iloc[tr][m2_cols], prep_mat[tr], qa_mat[tr])
        y_raw = df.iloc[tr]["label_excess_ret_20d"].to_numpy(dtype=np.float64)
        lo, hi = np.quantile(y_raw, [MODEL_CFG.winsor_lower_q, MODEL_CFG.winsor_upper_q])
        m_r = Ridge(alpha=MODEL_CFG.ridge_ret_alpha, random_state=MODEL_CFG.random_seed)
        m_r.fit(X_tr_lin, np.clip(y_raw, lo, hi))
        fold_coefs.append(m_r.coef_.astype(np.float64))
        feat_names = pre.feature_names_

    coef_mat = np.vstack(fold_coefs)  # (7, 68)
    feat_to_group: Dict[str, str] = {}
    for gname, gcols in FEATURE_GROUPS.items():
        for c in gcols:
            feat_to_group[c] = gname
    ridge_coef_rows: List[Dict[str, Any]] = []
    for j, fn in enumerate(feat_names):
        vals = coef_mat[:, j]
        mean_c = float(np.mean(vals))
        std_c = float(np.std(vals, ddof=1))
        pos_cnt = int(np.sum(vals > 0))
        neg_cnt = int(np.sum(vals < 0))
        sign_cons = max(pos_cnt, neg_cnt)
        grp = feat_to_group.get(fn, "embed_svd")
        ridge_coef_rows.append(
            {
                "feature": fn,
                "group": grp,
                "mean_coef": round(mean_c, 6),
                "abs_mean_coef": round(abs(mean_c), 6),
                "std_coef": round(std_c, 6),
                "sign_consistency": f"{sign_cons}/{len(folds_20)}",
                "sign_consistency_num": sign_cons,
                "direction": "+" if mean_c >= 0 else "-",
            }
        )
    ridge_coef_rows.sort(key=lambda r: r["abs_mean_coef"], reverse=True)

    # --- B. 新實驗 D：嚴格剔除所有 CLOSE_ONLY_FEATURE_GROUPS 之 Open(t=0) Walk-Forward ---
    close_only_set = {c for g in CLOSE_ONLY_FEATURE_GROUPS for c in FEATURE_GROUPS[g]}
    m0_open_cols = [c for c in wf_mod.resolve_ablation_features("M0_quant_base", exclude_close_only=True) if c not in close_only_set]
    m2_open_cols = [c for c in wf_mod.resolve_ablation_features("M2_plus_embed", exclude_close_only=True) if c not in close_only_set]
    vol_open_cols = [
        c
        for g in ("market_pre", "hard_event", "llm_sentiment", "embed_drift", "interactions", "short_quant_pre", "short_mm_pre")
        for c in FEATURE_GROUPS[g]
        if c not in close_only_set
    ]
    for cols_chk in (m0_open_cols, m2_open_cols, vol_open_cols):
        wf_mod.assert_no_leakage_columns(cols_chk)
        assert not (set(cols_chk) & close_only_set), "Open(t=0) 模型誤混入事件日收盤特徵！"

    n = len(df)
    p_m0_open = np.full(n, np.nan, dtype=np.float64)
    p_m2_open = np.full(n, np.nan, dtype=np.float64)
    p_v20_open = np.full(n, np.nan, dtype=np.float64)
    p_v5_open = np.full(n, np.nan, dtype=np.float64)

    for fold in folds_20:
        tr, te = fold.train_idx, fold.test_idx
        y_raw = df.iloc[tr]["label_open_excess_ret_20d"].to_numpy(dtype=np.float64)
        lo, hi = np.quantile(y_raw, [MODEL_CFG.winsor_lower_q, MODEL_CFG.winsor_upper_q])
        y_tr = np.clip(y_raw, lo, hi)

        # M0 Open Ridge
        pre0 = wf_mod.InWindowPreprocessor(use_embed_svd=False)
        _, X0_tr = pre0.fit_transform(df.iloc[tr][m0_open_cols])
        _, X0_te = pre0.transform(df.iloc[te][m0_open_cols])
        p_m0_open[te] = Ridge(alpha=MODEL_CFG.ridge_ret_alpha, random_state=MODEL_CFG.random_seed).fit(X0_tr, y_tr).predict(X0_te)

        # M2 Open Ridge
        pre2 = wf_mod.InWindowPreprocessor(use_embed_svd=True)
        _, X2_tr = pre2.fit_transform(df.iloc[tr][m2_open_cols], prep_mat[tr], qa_mat[tr])
        _, X2_te = pre2.transform(df.iloc[te][m2_open_cols], prep_mat[te], qa_mat[te])
        p_m2_open[te] = Ridge(alpha=MODEL_CFG.ridge_ret_alpha, random_state=MODEL_CFG.random_seed).fit(X2_tr, y_tr).predict(X2_te)

        # V20 Open Ridge (log RV -> exp with Jensen adj)
        prev20 = wf_mod.InWindowPreprocessor(use_embed_svd=True)
        _, Xv_tr = prev20.fit_transform(df.iloc[tr][vol_open_cols], prep_mat[tr], qa_mat[tr])
        _, Xv_te = prev20.transform(df.iloc[te][vol_open_cols], prep_mat[te], qa_mat[te])
        yv20 = df.iloc[tr]["label_log_rv_20d"].to_numpy(dtype=np.float64)
        mv20 = Ridge(alpha=MODEL_CFG.ridge_vol_alpha, random_state=MODEL_CFG.random_seed).fit(Xv_tr, yv20)
        res_v = float(np.var(yv20 - mv20.predict(Xv_tr), ddof=1))
        p_v20_open[te] = np.exp(mv20.predict(Xv_te) + 0.5 * res_v)

    for fold in folds_5:
        tr, te = fold.train_idx, fold.test_idx
        prev5 = wf_mod.InWindowPreprocessor(use_embed_svd=True)
        _, Xv5_tr = prev5.fit_transform(df.iloc[tr][vol_open_cols], prep_mat[tr], qa_mat[tr])
        _, Xv5_te = prev5.transform(df.iloc[te][vol_open_cols], prep_mat[te], qa_mat[te])
        yv5 = df.iloc[tr]["label_log_rv_5d"].to_numpy(dtype=np.float64)
        mv5 = Ridge(alpha=MODEL_CFG.ridge_vol_alpha, random_state=MODEL_CFG.random_seed).fit(Xv5_tr, yv5)
        res_v5 = float(np.var(yv5 - mv5.predict(Xv5_tr), ddof=1))
        p_v5_open[te] = np.exp(mv5.predict(Xv5_te) + 0.5 * res_v5)

    oos_mask = ~np.isnan(p_m2_open)
    open_oos = df.loc[
        oos_mask,
        [
            "event_id",
            "symbol",
            "event_trading_date",
            "post_20d_date",
            "pre_beta_60d",
            "optimism_score",
            "ambiguity_score",
            "label_ret_20d",
            "label_spx_ret_20d",
            "label_open_excess_ret_20d",
        ],
    ].copy()
    open_oos["pred_open_M0"] = p_m0_open[oos_mask]
    open_oos["pred_open_M2"] = p_m2_open[oos_mask]
    open_oos["pred_open_V20"] = p_v20_open[oos_mask]
    open_oos["pred_open_V5"] = p_v5_open[oos_mask]
    return open_oos.reset_index(drop=True), ridge_coef_rows


def simulate_open_entry_backtest(
    sig_df: pd.DataFrame,
    ohlcv_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    mode: str,
    hedge_mode: str,
    use_vol_targeting: bool,
    sim_dates_ref: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """嚴格 Open(t=0) -> Close(t+20) 日頻 Mark-to-Market 回測（Day 0 採盤中 Close/Open-1，Day 1..20 採日線 Close/Close-1）。"""
    spx = (
        macro_df[macro_df["symbol"] == "^GSPC"][["date", "open", "close"]]
        .drop_duplicates("date")
        .sort_values("date")
        .copy()
    )
    spx["date_str"] = pd.to_datetime(spx["date"]).dt.strftime("%Y-%m-%d")
    spx["cc_ret"] = spx["close"].astype(float).pct_change()
    spx["oc_ret"] = spx["close"].astype(float) / spx["open"].astype(float) - 1.0
    spx_cc = spx.set_index("date_str")["cc_ret"]
    spx_oc = spx.set_index("date_str")["oc_ret"]

    px = ohlcv_df[["symbol", "date", "open", "close"]].copy()
    px["date_str"] = pd.to_datetime(px["date"]).dt.strftime("%Y-%m-%d")
    piv_c = px.pivot(index="date_str", columns="symbol", values="close").sort_index()
    piv_o = px.pivot(index="date_str", columns="symbol", values="open").sort_index()
    stk_cc = piv_c.pct_change().reindex(spx_cc.index)
    stk_oc = (piv_c / piv_o - 1.0).reindex(spx_cc.index)

    all_dates = [str(d) for d in spx_cc.index]
    date_to_pos = {d: i for i, d in enumerate(all_dates)}
    sim_dates = list(sim_dates_ref)
    sim_idx = {d: i for i, d in enumerate(sim_dates)}
    n_days = len(sim_dates)

    hold_days = STRAT_CFG.hold_days
    stock_cost_rate = STRAT_CFG.stock_cost_bps_one_way / 10_000.0
    spy_cost_rate = STRAT_CFG.spy_hedge_cost_bps_one_way / 10_000.0

    # slot tuple: (symbol, mult, h_ratio, is_entry_day0, is_exit)
    active_slots: List[List[Tuple[str, float, float, bool, bool]]] = [[] for _ in range(n_days)]
    for row in sig_df.itertuples(index=False):
        if int(row.signal) != 1:
            continue
        pos = date_to_pos.get(str(row.event_trading_date))
        if pos is None or pos + hold_days >= len(all_dates):
            continue
        sym = str(row.symbol)
        if sym not in stk_cc.columns:
            continue
        mult = float(row.raw_mult)
        raw_beta = float(row.pre_beta_60d) if pd.notna(row.pre_beta_60d) else 1.0
        h_ratio = (
            float(np.clip(raw_beta, STRAT_CFG.beta_clip_min, STRAT_CFG.beta_clip_max))
            if (mode == "portable_alpha" and hedge_mode == "beta")
            else (1.0 if mode == "portable_alpha" else 0.0)
        )
        # step=0 為進場日盤中 Open(t=0)->Close(t=0)，step=1..20 為後續 20 交易日收盤對收盤
        for step in range(0, hold_days + 1):
            di = sim_idx.get(all_dates[pos + step])
            if di is not None:
                active_slots[di].append((sym, mult, h_ratio, step == 0, step == hold_days))

    unscaled_gross = np.zeros(n_days, dtype=np.float64)
    net_arr = np.zeros(n_days, dtype=np.float64)
    exp_arr = np.zeros(n_days, dtype=np.float64)
    net_dexp_arr = np.zeros(n_days, dtype=np.float64)
    ann_sqrt = float(np.sqrt(QUANT_CFG.trading_days_per_year))
    target_vol = STRAT_CFG.target_vol_portable_alpha if mode == "portable_alpha" else STRAT_CFG.target_vol_long_only
    lb = STRAT_CFG.vol_target_lookback_days
    prev_scale = 1.0

    for di, d_str in enumerate(sim_dates):
        slots = active_slots[di]
        if use_vol_targeting and di >= lb:
            real_v = float(np.std(unscaled_gross[di - lb : di], ddof=1) * ann_sqrt)
            cur_scale = float(np.clip(target_vol / real_v, STRAT_CFG.vol_target_min_scale, 1.0)) if real_v > 1e-6 else 1.0
        else:
            cur_scale = 1.0
        if not slots:
            prev_scale = cur_scale
            continue

        denom = max(sum(s[1] for s in slots), float(STRAT_CFG.min_slots_denom))
        spx_r_cc = float(spx_cc.loc[d_str]) if pd.notna(spx_cc.loc[d_str]) else 0.0
        spx_r_oc = float(spx_oc.loc[d_str]) if pd.notna(spx_oc.loc[d_str]) else 0.0
        day_unsc = day_gross = day_cost = day_exp = day_net_exp = 0.0

        for sym, mult, h_ratio, is_entry, is_exit in slots:
            w_base = min(STRAT_CFG.max_single_weight, mult / denom)
            w_eff = w_base * cur_scale
            r_stk_raw = stk_oc.at[d_str, sym] if is_entry else stk_cc.at[d_str, sym]
            r_stk = 0.0 if pd.isna(r_stk_raw) else float(r_stk_raw)
            r_spx = spx_r_oc if is_entry else spx_r_cc
            slot_r = (r_stk - h_ratio * r_spx) if mode == "portable_alpha" else r_stk

            day_unsc += w_base * slot_r
            day_gross += w_eff * slot_r
            day_exp += w_eff
            day_net_exp += w_eff * (1.0 - h_ratio) if mode == "portable_alpha" else w_eff

            unit_cost = stock_cost_rate + h_ratio * spy_cost_rate
            if is_entry:
                day_cost += w_eff * unit_cost
            if is_exit:
                day_cost += w_eff * unit_cost
            if use_vol_targeting and (not is_entry) and abs(cur_scale - prev_scale) > 1e-6:
                day_cost += w_base * abs(cur_scale - prev_scale) * unit_cost

        unscaled_gross[di] = day_unsc
        net_arr[di] = day_gross - day_cost
        exp_arr[di] = day_exp
        net_dexp_arr[di] = day_net_exp
        prev_scale = cur_scale

    spx_sim = spx_cc.loc[sim_dates].fillna(0.0).to_numpy(dtype=np.float64)
    ddf = pd.DataFrame(
        {
            "date": sim_dates,
            "net_ret": net_arr,
            "spx_ret": spx_sim,
            "exposure": exp_arr,
            "net_dollar_exposure": net_dexp_arr,
        }
    )
    m = s6.compute_extended_equity_metrics(ddf["net_ret"], bench_ret=ddf["spx_ret"] if mode == "long_only" else None)
    return ddf, {
        "n_trades": int((sig_df["signal"] == 1).sum()),
        "net_sharpe": m["sharpe"],
        "net_ann_ret": m["ann_return"],
        "net_ann_vol": m["ann_vol"],
        "net_mdd": m["max_drawdown"],
        "net_calmar": m["calmar"],
        "net_cum_ret": m["cum_return"],
    }


# ==================== 5. 維度 1/2/3 與 Step 5 完整統計檢定管線 ====================
def evaluate_quarterly_rankic_and_q5(panel: pd.DataFrame) -> Dict[str, Any]:
    """T1-5 與 T2-4：26 季橫斷面 RankIC 檢定、IC 波動收斂 Bootstrap、Q5 右側報酬差檢定。"""
    df = panel.copy()
    dt = pd.to_datetime(df["event_trading_date"])
    df["cal_qtr"] = dt.dt.year.astype(str) + "Q" + dt.dt.quarter.astype(str)
    models = {
        "M0_quant_base": "pred_ret20_M0_quant_base_ridge",
        "M1_plus_llm": "pred_ret20_M1_plus_llm_ridge",
        "M2_plus_embed": "pred_ret20_M2_plus_embed_ridge",
        "M3_full_multimodal": "pred_ret20_M3_full_multimodal_ridge",
    }

    qtr_ic: Dict[str, List[float]] = {k: [] for k in models}
    qtrs = sorted(df["cal_qtr"].unique())
    valid_qtrs: List[str] = []
    for q in qtrs:
        sub = df[df["cal_qtr"] == q]
        if len(sub) < 15:
            continue
        valid_qtrs.append(q)
        y = sub["label_excess_ret_20d"].to_numpy(dtype=np.float64)
        for mk, col in models.items():
            ic_val = float(stats.spearmanr(sub[col].to_numpy(dtype=np.float64), y).statistic)
            qtr_ic[mk].append(ic_val)

    single_ic_tests: Dict[str, Any] = {}
    for mk in models:
        arr = np.asarray(qtr_ic[mk], dtype=np.float64)
        nw = newey_west_mean_test(arr, lags=STAT_CFG.quarterly_nw_lags, annualize_factor=1.0)
        w_stat, w_p = stats.wilcoxon(arr, alternative="greater")
        ic_std = float(np.std(arr, ddof=1))
        single_ic_tests[mk] = {
            "n_quarters": int(len(arr)),
            "mean_ic": round(float(np.mean(arr)), 5),
            "std_ic": round(ic_std, 5),
            "icir": round(float(np.mean(arr) / ic_std), 4) if ic_std > 1e-12 else 0.0,
            "pos_qtr_ratio": round(float(np.mean(arr > 0)), 4),
            "nw_t_stat": nw["t_stat"],
            "nw_p_two_sided": nw["p_two_sided"],
            "nw_p_one_sided": nw["p_one_sided"],
            "wilcoxon_stat": round(float(w_stat), 2),
            "wilcoxon_p_one_sided": round(float(w_p), 6),
        }

    # 配對比較：M2 / M3 vs. M0（季度 IC 均值差 + IC 變異數收斂 Bootstrap + Q5 右側報酬差）
    paired_ic_q5: Dict[str, Any] = {}
    ic_m0 = np.asarray(qtr_ic["M0_quant_base"], dtype=np.float64)
    rng = np.random.default_rng(STAT_CFG.random_seed)
    n_q = len(ic_m0)
    boot_idx = rng.integers(0, n_q, size=(STAT_CFG.bootstrap_iters, n_q))

    # 因果 Q5 選股標記（M0 vs M2/M3）
    spec_m0 = s6.StrategySpec("tmp_m0", models["M0_quant_base"], "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol")
    sdf_m0 = s6.assign_three_engine_signals(panel, spec_m0)
    q5_m0_mask = sdf_m0["raw_selected"].to_numpy(dtype=bool)

    for mk in ("M2_plus_embed", "M3_full_multimodal"):
        ic_m = np.asarray(qtr_ic[mk], dtype=np.float64)
        diff_ic = ic_m - ic_m0
        nw_d = newey_west_mean_test(diff_ic, lags=STAT_CFG.quarterly_nw_lags, annualize_factor=1.0)

        # IC 標準差收斂 Bootstrap（std_m - std_m0 < 0 代表波動更穩定）
        std_diff_obs = float(np.std(ic_m, ddof=1) - np.std(ic_m0, ddof=1))
        std_ratio_obs = float(np.std(ic_m, ddof=1) / np.std(ic_m0, ddof=1))
        sd_m_b = ic_m[boot_idx].std(axis=1, ddof=1)
        sd_0_b = ic_m0[boot_idx].std(axis=1, ddof=1)
        sd_diff_b = sd_m_b - sd_0_b
        p_vol_lower = float((1.0 + np.sum(sd_diff_b >= 0.0)) / (STAT_CFG.bootstrap_iters + 1.0))

        # Q5 右側組單筆報酬差（按事件日計算日均 Q5 報酬差再行 Date-Clustered/NW 檢定）
        spec_m = s6.StrategySpec(f"tmp_{mk}", models[mk], "p20vol_V3_full_20d_sv_ridge_cv", "p5vol_S3_full_5d_ens_vol")
        sdf_m = s6.assign_three_engine_signals(panel, spec_m)
        q5_m_mask = sdf_m["raw_selected"].to_numpy(dtype=bool)

        # 單獨檢定 Q5 均報酬（Date-Clustered SE）與配對差值（依共同交易日與全交易日對照）
        r_m = sdf_m.loc[q5_m_mask, "label_excess_ret_20d"].to_numpy(dtype=np.float64)
        r_0 = sdf_m0.loc[q5_m0_mask, "label_excess_ret_20d"].to_numpy(dtype=np.float64)
        cl_m = date_clustered_mean_test(r_m, sdf_m.loc[q5_m_mask, "event_trading_date"])
        cl_0 = date_clustered_mean_test(r_0, sdf_m0.loc[q5_m0_mask, "event_trading_date"])

        # 配對不重疊差異事件（僅 M 選到 vs 僅 M0 選到）及季度 Q5 均報酬差
        tmp_q = sdf_m[["event_trading_date", "label_excess_ret_20d"]].copy()
        tmp_q["cal_qtr"] = pd.to_datetime(tmp_q["event_trading_date"]).dt.year.astype(str) + "Q" + pd.to_datetime(tmp_q["event_trading_date"]).dt.quarter.astype(str)
        tmp_q["sel_m"] = q5_m_mask
        tmp_q["sel_0"] = q5_m0_mask
        q5_qtr_diff: List[float] = []
        for q in valid_qtrs:
            sq = tmp_q[tmp_q["cal_qtr"] == q]
            if sq["sel_m"].any() and sq["sel_0"].any():
                q5_qtr_diff.append(
                    float(sq.loc[sq["sel_m"], "label_excess_ret_20d"].mean())
                    - float(sq.loc[sq["sel_0"], "label_excess_ret_20d"].mean())
                )
        q5_nw = newey_west_mean_test(q5_qtr_diff, lags=STAT_CFG.quarterly_nw_lags, annualize_factor=1.0)

        paired_ic_q5[f"{mk}_vs_M0"] = {
            "ic_mean_diff": round(float(np.mean(diff_ic)), 5),
            "ic_diff_nw_t": nw_d["t_stat"],
            "ic_diff_nw_p_two": nw_d["p_two_sided"],
            "ic_diff_nw_p_one": nw_d["p_one_sided"],
            "ic_std_diff": round(std_diff_obs, 5),
            "ic_std_ratio": round(std_ratio_obs, 4),
            "ic_std_lower_p_one": round(p_vol_lower, 6),
            "q5_mean_model": cl_m["mean"],
            "q5_t_model_clustered": cl_m["t_stat"],
            "q5_p_model_one": cl_m["p_one_sided"],
            "q5_mean_m0": cl_0["mean"],
            "q5_t_m0_clustered": cl_0["t_stat"],
            "q5_qtr_diff_mean": round(float(np.mean(q5_qtr_diff)), 6),
            "q5_qtr_diff_nw_t": q5_nw["t_stat"],
            "q5_qtr_diff_nw_p_two": q5_nw["p_two_sided"],
            "q5_qtr_diff_nw_p_one": q5_nw["p_one_sided"],
        }

    return {"single_models": single_ic_tests, "paired_vs_m0": paired_ic_q5}


def evaluate_volatility_dm_and_delong() -> Dict[str, Any]:
    """T2-5：波動率模型 Diebold-Mariano (QLIKE) 與 DeLong (ROC-AUC) 配對顯著性檢定。"""
    p_orig = pq.read_table(OOS_PREDICTIONS_PATH).to_pandas().sort_values(["event_trading_date", "event_id"]).reset_index(drop=True)
    p_20sv = pq.read_table(OOS_PREDICTIONS_20D_SV_PATH).to_pandas().sort_values(["event_trading_date", "event_id"]).reset_index(drop=True)
    p_5d = pq.read_table(OOS_PREDICTIONS_5D_PATH).to_pandas().sort_values(["event_trading_date", "event_id"]).reset_index(drop=True)

    df20 = p_20sv.merge(p_orig[["event_id", "pred_rv20_M3_full_multimodal_ridge"]], on="event_id", how="inner")
    y20 = df20["label_rv_20d"].to_numpy(dtype=np.float64)
    y20_bin = (y20 >= float(np.quantile(y20, 0.80))).astype(int)
    d20 = df20["event_trading_date"].astype(str).tolist()

    y5 = p_5d["label_rv_5d"].to_numpy(dtype=np.float64)
    y5_bin = (y5 >= float(np.quantile(y5, 0.80))).astype(int)
    d5 = p_5d["event_trading_date"].astype(str).tolist()

    pairs = [
        ("20d_V3_vs_V0_semantic_value", y20, y20_bin, df20["p20vol_V3_full_20d_sv_ridge_cv"], df20["p20vol_V0_quant_20d_sv_ridge_cv"], d20, 20),
        ("20d_V3_vs_orig_M3_shortvol_upgrade", y20, y20_bin, df20["p20vol_V3_full_20d_sv_ridge_cv"], df20["pred_rv20_M3_full_multimodal_ridge"], d20, 20),
        ("5d_S3_vs_S0_full_multimodal", y5, y5_bin, p_5d["p5vol_S3_full_5d_ens_vol"], p_5d["p5vol_S0_quant_5d_ens_vol"], d5, 5),
        ("5d_S1b_vs_S0_llm_short_mm", y5, y5_bin, p_5d["p5vol_S1b_llm_short_mm_5d_ens_vol"], p_5d["p5vol_S0_quant_5d_ens_vol"], d5, 5),
    ]
    out: Dict[str, Any] = {}
    for pname, yv, yb, s_new, s_base, dt_list, lag_h in pairs:
        out[pname] = {
            "dm_qlike": diebold_mariano_qlike_test(yv, s_new.to_numpy(dtype=np.float64), s_base.to_numpy(dtype=np.float64), dt_list, lags=lag_h),
            "delong_auc": delong_paired_auc_test(yb, s_new.to_numpy(dtype=np.float64), s_base.to_numpy(dtype=np.float64)),
        }
    return out


def evaluate_candidate_pool_risk_recall(panel: pd.DataFrame, sig_m2: pd.DataFrame) -> Dict[str, Any]:
    """Step 5.2：針對實際交易候選池（679 筆 M2 Top 20%）獨立核算風險模型 Recall 與嚴重崩盤捕獲率。"""
    p20 = pq.read_table(OOS_PREDICTIONS_20D_SV_PATH).to_pandas().sort_values(["event_trading_date", "event_id"]).reset_index(drop=True)
    p5 = pq.read_table(OOS_PREDICTIONS_5D_PATH).to_pandas().sort_values(["event_trading_date", "event_id"]).reset_index(drop=True)

    cand_ids = set(sig_m2.loc[sig_m2["raw_selected"], "event_id"].astype(str))
    out: Dict[str, Any] = {"n_candidates": int(len(cand_ids))}

    for h_key, df_h, pcol, ycol in (
        ("20d_V3", p20, "p20vol_V3_full_20d_sv_ridge_cv", "label_rv_20d"),
        ("5d_S3", p5, "p5vol_S3_full_5d_ens_vol", "label_rv_5d"),
    ):
        # 嚴格使用全體母體過去 240 場因果分位（與實戰策略 100% 相同）
        pr_all = cm_mod.compute_causal_pct_rank(df_h, pcol)
        valid_all = ~np.isnan(pr_all)
        cand_mask = valid_all & df_h["event_id"].astype(str).isin(cand_ids).to_numpy()
        y_all = df_h.loc[valid_all, ycol].to_numpy(dtype=np.float64)
        y_c = df_h.loc[cand_mask, ycol].to_numpy(dtype=np.float64)
        pr_c = pr_all[cand_mask]
        sc_c = df_h.loc[cand_mask, pcol].to_numpy(dtype=np.float64)

        out[h_key] = {}
        for q in STRAT_CFG.cm_risk_quantiles:
            qlbl = f"P{int(round(q * 100))}"
            thr_rv = float(np.quantile(y_all, q))
            yt = (y_c >= thr_rv).astype(int)
            yp = (pr_c >= q).astype(int)
            tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            auc = float(roc_auc_score(yt, sc_c)) if len(np.unique(yt)) == 2 else float("nan")
            sev50_mask = y_c >= 0.50
            sev50_rec = float(np.mean(pr_c[sev50_mask] >= q)) if sev50_mask.any() else float("nan")
            out[h_key][qlbl] = {
                "n_cand_eval": int(len(y_c)),
                "rv_threshold": round(thr_rv, 4),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "recall": round(rec, 4),
                "specificity": round(spec, 4),
                "precision": round(prec, 4),
                "roc_auc": round(auc, 4),
                "severe_50pct_n": int(sev50_mask.sum()),
                "severe_50pct_recall": round(sev50_rec, 4) if np.isfinite(sev50_rec) else None,
            }
    return out


# ==================== 6. 視覺化圖表與 Markdown 報告 ====================
def plot_stat_significance_summary(results: Dict[str, Any], out_path: Path) -> None:
    """產出 1x3 統計顯著性總結圖：(a) Sharpe 95% Block-Bootstrap CI 森林圖；(b) 關鍵配對檢定摘要；(c) L2-Ridge 穩定特徵權重。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    # (a) Forest Plot: Sharpe Ratio & 95% Circular Block-Bootstrap CI (Caliber 1 vs Caliber 2 Excess)
    ax = axes[0]
    order_keys = [
        ("LO_R4_M2_FullRevised", "LO-R4 M2 (Champion)", "#1E8449"),
        ("LO_R4_M0_QuantVolOnly", "LO-R4 M0 (Fair Quant)", "#5DADE2"),
        ("BN_L1_M2_Embed", "BN-L1 M2 (Mkt-Neutral)", "#1B4F72"),
        ("BN_L0_M0_Quant", "BN-L0 M0 (Quant Neutral)", "#7FB3D5"),
        ("Overlay_SPX_Plus_BN_L1", "SPX + BN-L1 Overlay", "#8E44AD"),
        ("SPY_VolTarget_12pct", "SPY VolTarget 12%", "#D35400"),
        ("SPX_BuyHold", "S&P 500 Buy&Hold", "#566573"),
    ]
    y_pos = np.arange(len(order_keys))
    d1_rf0 = results["dim1_strategy_significance"]["caliber1_rf0"]
    d1_tbill = results["dim1_strategy_significance"]["caliber2_tbill"]

    for i, (sk, lbl, col) in enumerate(order_keys):
        b0 = d1_rf0[sk]["bootstrap_sharpe"]
        bt = d1_tbill[sk]["bootstrap_sharpe"]
        # Caliber 1 (Rf=0)
        ax.errorbar(
            b0["sharpe_ann"],
            i - 0.14,
            xerr=[[b0["sharpe_ann"] - b0["ci_95_low"]], [b0["ci_95_high"] - b0["sharpe_ann"]]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.1,
            capsize=3.5,
            markersize=6.5,
            label="Caliber 1 (Rf=0%)" if i == 0 else None,
        )
        # Caliber 2 (3M T-Bill Excess)
        ax.errorbar(
            bt["sharpe_ann"],
            i + 0.14,
            xerr=[[bt["sharpe_ann"] - bt["ci_95_low"]], [bt["ci_95_high"] - bt["sharpe_ann"]]],
            fmt="s",
            color=col,
            mfc="white",
            ecolor=col,
            elinewidth=1.4,
            ls="--",
            capsize=3.0,
            markersize=5.6,
            alpha=0.85,
            label="Caliber 2 (3M T-Bill Excess)" if i == 0 else None,
        )
        ax.text(
            b0["ci_95_high"] + 0.04,
            i - 0.14,
            f"{b0['sharpe_ann']:.2f} / {bt['sharpe_ann']:.2f}",
            va="center",
            fontsize=7.1,
            fontweight="bold" if i in (0, 2) else "normal",
            color=col,
        )

    ax.axvline(0.0, color="#C0392B", ls=":", lw=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[1] for x in order_keys], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(-0.25, 2.65)
    ax.set_xlabel("Annualized Net Sharpe Ratio (95% Block-Bootstrap CI)", fontsize=8.3)
    ax.set_title("(a) Strategy vs. Fair Benchmarks: Sharpe 95% CI", fontsize=9.4, fontweight="bold", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, framealpha=0.92, fontsize=7.0)
    ax.grid(axis="x", alpha=0.25)

    # (b) Key Significance t-Statistics & CAPM Alpha (Caliber 2 T-Bill Excess)
    ax = axes[1]
    t_items = [
        ("LO-R4 M2 CAPM Alpha (T-Bill)", results["dim3_vs_market"]["T3_1_LO_R4_vs_SPX"]["caliber2_tbill"]["capm"]["alpha_t"], results["dim3_vs_market"]["T3_1_LO_R4_vs_SPX"]["caliber2_tbill"]["capm"]["alpha_p_two_sided"]),
        ("LO-R4 M0 CAPM Alpha (Quant)", results["dim3_vs_market"]["T3_1b_LO_R4_M0_CAPM"]["caliber2_tbill"]["alpha_t"], results["dim3_vs_market"]["T3_1b_LO_R4_M0_CAPM"]["caliber2_tbill"]["alpha_p_two_sided"]),
        ("BN-L1 M2 CAPM Alpha (T-Bill)", results["dim3_vs_market"]["T3_4_BN_L1_CAPM"]["caliber2_tbill"]["alpha_t"], results["dim3_vs_market"]["T3_4_BN_L1_CAPM"]["caliber2_tbill"]["alpha_p_two_sided"]),
        ("BN-L0 M0 CAPM Alpha (Quant)", results["dim3_vs_market"]["T3_4c_BN_L0_M0_CAPM"]["caliber2_tbill"]["alpha_t"], results["dim3_vs_market"]["T3_4c_BN_L0_M0_CAPM"]["caliber2_tbill"]["alpha_p_two_sided"]),
        ("20d M2 26-Qtr RankIC (NW)", results["dim1_model_ic"]["single_models"]["M2_plus_embed"]["nw_t_stat"], results["dim1_model_ic"]["single_models"]["M2_plus_embed"]["nw_p_two_sided"]),
        ("20d M0 26-Qtr RankIC (Quant)", results["dim1_model_ic"]["single_models"]["M0_quant_base"]["nw_t_stat"], results["dim1_model_ic"]["single_models"]["M0_quant_base"]["nw_p_two_sided"]),
        ("LO-R4 M2 vs Fair M0 (LW Diff)", results["dim2_vs_quant_baseline"]["T2_3_LO_R4_M2_vs_M0_QuantVolOnly"]["caliber2_tbill"]["ledoit_wolf"]["student_t"], results["dim2_vs_quant_baseline"]["T2_3_LO_R4_M2_vs_M0_QuantVolOnly"]["caliber2_tbill"]["ledoit_wolf"]["p_two_sided"]),
        ("BN-L1 M2 vs BN-L0 M0 (LW Diff)", results["dim2_vs_quant_baseline"]["T2_1_BN_L1_M2_vs_BN_L0_M0"]["caliber2_tbill"]["ledoit_wolf"]["student_t"], results["dim2_vs_quant_baseline"]["T2_1_BN_L1_M2_vs_BN_L0_M0"]["caliber2_tbill"]["ledoit_wolf"]["p_two_sided"]),
    ]
    yt = np.arange(len(t_items))
    tvals = [x[1] for x in t_items]
    pvals = [x[2] for x in t_items]
    cols_b = ["#1E8449" if p <= 0.05 else ("#D4AC0D" if p <= 0.10 else "#7F8C8D") for p in pvals]
    ax.barh(yt, tvals, color=cols_b, alpha=0.88, height=0.58)
    for i, (tv, pv) in enumerate(zip(tvals, pvals)):
        star = "***" if pv < 0.01 else ("**" if pv <= 0.05 else ("*" if pv <= 0.10 else "n.s."))
        ax.text(tv + 0.08, i, f"t={tv:.2f} (p={pv:.3f}, {star})", va="center", fontsize=7.2, fontweight="bold", color="#1B2631")
    ax.axvline(1.96, color="#1E8449", ls="--", lw=1.3, label="5% two-sided (t=1.96)")
    ax.axvline(1.645, color="#D4AC0D", ls=":", lw=1.2, label="10% two-sided (t=1.65)")
    ax.set_yticks(yt)
    ax.set_yticklabels([x[0] for x in t_items], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0.0, max(tvals) * 1.65)
    ax.set_xlabel("HAC / Studentized t-Statistic (Caliber 2: Real 3M T-Bill)", fontsize=8.3)
    ax.set_title("(b) Core Hypothesis Tests (t-Stat & Two-Sided p)", fontsize=9.4, fontweight="bold", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, framealpha=0.92, fontsize=6.9)
    ax.grid(axis="x", alpha=0.25)

    # (c) L2-Ridge M2_plus_embed Top 12 Standardized Feature Coefficients Across 7 Expanding Folds
    ax = axes[2]
    top_feats = results["step5_diagnostics"]["ridge_m2_top_features"][:12]
    yf = np.arange(len(top_feats))
    cvals_pct = [r["mean_coef"] * 100.0 for r in top_feats]
    cstds_pct = [r["std_coef"] * 100.0 for r in top_feats]
    grp_colors = {
        "llm_sentiment": "#8E44AD",
        "embed_drift": "#1E8449",
        "embed_svd": "#16A085",
        "market_pre": "#2E86C1",
        "hard_event": "#E67E22",
        "event_day_close_only": "#7F8C8D",
    }
    grp_tags = {
        "llm_sentiment": "llm",
        "embed_drift": "drift",
        "embed_svd": "svd",
        "market_pre": "mkt",
        "hard_event": "hard",
        "event_day_close_only": "evnt",
    }
    fcols = [grp_colors.get(r["group"], "#34495E") for r in top_feats]
    ax.barh(yf, cvals_pct, xerr=cstds_pct, color=fcols, alpha=0.88, height=0.62, capsize=2.5, ecolor="#34495E")
    for i, r in enumerate(top_feats):
        v = cvals_pct[i]
        ha = "left" if v >= 0 else "right"
        ax.text(v + (cstds_pct[i] + 0.02 if v >= 0 else -(cstds_pct[i] + 0.02)), i, r["sign_consistency"], va="center", ha=ha, fontsize=6.8, color="#1B2631", fontweight="bold")
    ax.axvline(0.0, color="#2C3E50", lw=0.9)
    ax.set_yticks(yf)
    ax.set_yticklabels([f"{r['feature']} [{grp_tags.get(r['group'], r['group'][:4])}]" for r in top_feats], fontsize=7.3)
    ax.invert_yaxis()
    lim_x = max(abs(v) + s for v, s in zip(cvals_pct, cstds_pct)) * 1.35
    ax.set_xlim(-lim_x, lim_x)
    ax.set_xlabel("Mean Standardized Coef (% / 1 SD, +/-1 Fold SD)", fontsize=8.3)
    ax.set_title("(c) L2-Ridge M2 Feature Weights (7 Folds, Sign Ratio)", fontsize=9.4, fontweight="bold", pad=8)
    from matplotlib.patches import Patch

    leg_handles = [
        Patch(facecolor="#2E86C1", label="Pre-Market [mkt]"),
        Patch(facecolor="#16A085", label="Embed SVD [svd]"),
        Patch(facecolor="#1E8449", label="Embed Drift [drift]"),
        Patch(facecolor="#7F8C8D", label="Event-Day [evnt]"),
    ]
    ax.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, framealpha=0.92, fontsize=6.7)
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Stage 6 Pre-Registered Statistical Significance & Fair Benchmark Audit (OOS 2019-2025, T=1,614 Days)",
        fontsize=11.0,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout(pad=1.4)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_stat_sig_markdown(results: Dict[str, Any], out_path: Path) -> None:
    """輸出完整、零隱匿之中文統計顯著性稽核報告（Markdown）。"""
    d1_0 = results["dim1_strategy_significance"]["caliber1_rf0"]
    d1_t = results["dim1_strategy_significance"]["caliber2_tbill"]
    lines: List[str] = [
        "# Stage 6 統計顯著性驗證與公平基準對照實驗報告（Pre-Registered）",
        "",
        f"- **驗證期間**：`{results['oos_period']}`（$T = {results['n_days']}$ 交易日，約 {results['n_days']/252.0:.2f} 年）",
        f"- **事前鎖定參數**：`seed={STAT_CFG.random_seed}`, `NW lags={STAT_CFG.newey_west_lags}`, `Block Bootstrap B={STAT_CFG.bootstrap_iters} (b={STAT_CFG.bootstrap_block_len})`, `DSR N_trials={STAT_CFG.dsr_n_trials}`",
        f"- **3M 美債（`^IRX`）期間平均年化無風險利率**：`{results['irx_ann_mean_pct']:.3f}%`（嚴格事前 $t-1$ 對齊，零前視）",
        "",
        "## 一、維度一：主力策略與基準「本身顯著性」（雙無風險利率口徑）",
        "",
        "| 策略 / 基準 | 口徑 | Net Sharpe | NW 均值 t (雙尾 p) | Lo HAC SE (p) | Block-Boot 95% CI | DSR(N=22, 理論 / 實證) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sk in ("LO_R4_M2_FullRevised", "BN_L1_M2_Embed", "BN_R4_M2_FullRevised", "LO_L1_M2_Embed", "LO_R4_M0_QuantVolOnly", "SPY_VolTarget_12pct", "Overlay_SPX_Plus_BN_L1", "SPX_BuyHold"):
        for clbl, bucket in (("Rf=0%", d1_0), ("3M T-Bill", d1_t)):
            r = bucket[sk]
            nw = r["nw_mean"]
            lo = r["lo_sharpe"]
            bb = r["bootstrap_sharpe"]
            dsr = r["dsr_n22"]
            dsr_str = f"{dsr['dsr_null_prob']*100:.1f}% / {dsr.get('dsr_empirical_prob', 0)*100:.1f}%"
            lines.append(
                f"| `{sk}` | {clbl} | **{lo['sharpe_ann']:.3f}** | {nw['t_stat']:.2f} ({nw['p_two_sided']:.4f}) | "
                f"{lo['se_lo_hac']:.3f} ({lo['p_two_sided']:.4f}) | [{bb['ci_95_low']:.2f}, {bb['ci_95_high']:.2f}] | {dsr_str} |"
            )

    # T1-4 單筆交易
    lines.extend(["", "### T1-4 單筆交易顯著性（勝率二項檢定 ＋ Date-Clustered SE 均值檢定）", ""])
    lines.append("| 策略 | 交易筆數 | 日期群集數 | 勝率 (單尾 p) | 單筆均淨報 | Clustered t (雙尾 p) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for sk, tr in results["dim1_trade_level"].items():
        lines.append(
            f"| `{sk}` | {tr['n_trades']} | {tr['clustered_mean']['n_clusters']} | "
            f"**{tr['win_rate']*100:.1f}%** (p={tr['binom_p_one_sided']:.5f}) | "
            f"{tr['clustered_mean']['mean']*100:+.3f}% | **{tr['clustered_mean']['t_stat']:.2f}** (p={tr['clustered_mean']['p_two_sided']:.5f}) |"
        )

    # T1-5 & T2-4 26 季 RankIC
    lines.extend(["", "### T1-5 與 T2-4：20d 報酬模型 26 季 RankIC 與右側 Q5 檢定", ""])
    lines.append("| 模型 | 季均 IC | IC 標準差 | ICIR | 正季比例 | NW t (雙尾 p) | Wilcoxon 單尾 p |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mk, ic in results["dim1_model_ic"]["single_models"].items():
        lines.append(
            f"| `{mk}` | **{ic['mean_ic']:+.4f}** | {ic['std_ic']:.4f} | **{ic['icir']:.3f}** | "
            f"{ic['pos_qtr_ratio']*100:.1f}% | **{ic['nw_t_stat']:.2f}** ({ic['nw_p_two_sided']:.4f}) | {ic['wilcoxon_p_one_sided']:.4f} |"
        )
    lines.append("")
    for pk, pv in results["dim1_model_ic"]["paired_vs_m0"].items():
        lines.append(
            f"- **{pk}**：季均 IC 差 `{pv['ic_mean_diff']:+.4f}`（NW t={pv['ic_diff_nw_t']:.2f}, 雙尾 p={pv['ic_diff_nw_p_two']:.4f}）；"
            f"IC 標準差變化 `{pv['ic_std_diff']:+.4f}`（比值 {pv['ic_std_ratio']:.2f}x, 單尾收斂 p={pv['ic_std_lower_p_one']:.4f}）；"
            f"Q5 單筆均報 `{pv['q5_mean_model']*100:+.2f}%` vs. M0 `{pv['q5_mean_m0']*100:+.2f}%`（季度 Q5 差 NW t={pv['q5_qtr_diff_nw_t']:.2f}, 雙尾 p={pv['q5_qtr_diff_nw_p_two']:.4f}）。"
        )

    # 維度二
    lines.extend(["", "## 二、維度二：多模態語義 vs. 純量價基準（含新實驗 A 公平純多頭對照）", ""])
    lines.append("| 配對比較 | 口徑 | SR1 vs SR2 (ΔSR) | Ledoit-Wolf t (雙尾/單尾 p) | 日報酬差 NW t (雙尾 p) | MDD 改善 (單尾 p) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for pk, pv in results["dim2_vs_quant_baseline"].items():
        for clbl, ck in (("Rf=0%", "caliber1_rf0"), ("3M T-Bill", "caliber2_tbill")):
            lw = pv[ck]["ledoit_wolf"]
            nw = pv[ck]["ret_diff_nw"]
            md = pv[ck].get("mdd_diff")
            md_str = f"{md['mdd_improvement']*100:+.2f}% (p={md['p_one_sided_shallower']:.4f})" if md else "—"
            lines.append(
                f"| `{pk}` | {clbl} | {lw['sr1']:.3f} vs {lw['sr2']:.3f} (**{lw['delta_sr']:+.3f}**) | "
                f"{lw['student_t']:.2f} ({lw['p_two_sided']:.4f} / {lw['p_one_sided']:.4f}) | "
                f"{nw['t_stat']:.2f} ({nw['p_two_sided']:.4f}) | {md_str} |"
            )

    lines.extend(["", "### T2-5 波動率模型 Diebold-Mariano (QLIKE) 與 DeLong (ROC-AUC) 配對檢定", ""])
    lines.append("| 配對比較 | QLIKE 新 vs 舊 (差值) | DM t (雙尾 p) | AUC 新 vs 舊 (ΔAUC) | DeLong z (雙尾 p) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for vk, vv in results["dim2_volatility_dm_delong"].items():
        dm = vv["dm_qlike"]
        dl = vv["delong_auc"]
        lines.append(
            f"| `{vk}` | {dm['qlike_new']:.4f} vs {dm['qlike_base']:.4f} (**{dm['qlike_diff']:+.4f}**) | "
            f"**{dm['dm_t']:.2f}** (p={dm['p_two_sided']:.5f}) | "
            f"{dl['auc_new']:.4f} vs {dl['auc_base']:.4f} (**{dl['delta_auc']:+.4f}**) | "
            f"**{dl['z_stat']:.2f}** (p={dl['p_two_sided']:.5f}) |"
        )

    # 維度三
    lines.extend(["", "## 三、維度三：策略 vs. 大盤與風險對齊大盤（含新實驗 B & Overlay）", ""])
    lines.append("| 檢定項目 | 口徑 | SR1 vs SR2 (ΔSR) | Ledoit-Wolf t (雙尾 p) | CAPM 年化 α (NW t, 雙尾 p) | Beta (p vs 0) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for tk in ("T3_1_LO_R4_vs_SPX", "T3_2_LO_R4_vs_SPY_VT12", "T3_2b_LO_R4_vs_SPY_Fixed41", "T3_3_Overlay_vs_SPX"):
        tv = results["dim3_vs_market"][tk]
        for clbl, ck in (("Rf=0%", "caliber1_rf0"), ("3M T-Bill", "caliber2_tbill")):
            lw = tv[ck]["ledoit_wolf"]
            cp = tv[ck]["capm"]
            lines.append(
                f"| `{tk}` | {clbl} | {lw['sr1']:.3f} vs {lw['sr2']:.3f} (**{lw['delta_sr']:+.3f}**) | "
                f"**{lw['student_t']:.2f}** ({lw['p_two_sided']:.4f}) | "
                f"**{cp['alpha_ann']*100:+.2f}%** (t={cp['alpha_t']:.2f}, p={cp['alpha_p_two_sided']:.4f}) | "
                f"{cp['beta']:+.3f} ({cp['beta_p_vs_zero']:.4f}) |"
            )
    for tk in ("T3_4_BN_L1_CAPM", "T3_4c_BN_L0_M0_CAPM", "T3_1b_LO_R4_M0_CAPM", "T3_4b_BN_R4_CAPM"):
        tv = results["dim3_vs_market"][tk]
        for clbl, ck in (("Rf=0%", "caliber1_rf0"), ("3M T-Bill", "caliber2_tbill")):
            cp = tv[ck]
            lines.append(
                f"| `{tk}` | {clbl} | — | — | **{cp['alpha_ann']*100:+.2f}%** (t={cp['alpha_t']:.2f}, p={cp['alpha_p_two_sided']:.4f}) | "
                f"**{cp['beta']:+.4f}** (p={cp['beta_p_vs_zero']:.4f}) |"
            )

    # 新實驗 D
    lines.extend(["", "## 四、新實驗 D：無收盤特徵 `Open(t=0)` 進場對照（排除執行時間差）", ""])
    lines.append("| Open(t=0) 策略 | 交易筆數 | Net Sharpe (Rf=0 / T-Bill) | 年化淨報 | MDD | NW t (雙尾 p, T-Bill) | CAPM α (NW t, p, T-Bill) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ok, ov in results["new_exp_d_open_entry"].items():
        if not isinstance(ov, dict) or "stats" not in ov:
            continue
        st = ov["stats"]
        t_nw = ov["caliber2_tbill"]["nw_mean"]
        t_cp = ov["caliber2_tbill"]["capm"]
        sr_t = ov["caliber2_tbill"]["lo_sharpe"]["sharpe_ann"]
        lines.append(
            f"| `{ok}` | {st['n_trades']} | **{st['net_sharpe']:.3f} / {sr_t:.3f}** | {st['net_ann_ret']*100:+.2f}% | "
            f"{st['net_mdd']*100:.2f}% | {t_nw['t_stat']:.2f} ({t_nw['p_two_sided']:.4f}) | "
            f"{t_cp['alpha_ann']*100:+.2f}% (t={t_cp['alpha_t']:.2f}, p={t_cp['alpha_p_two_sided']:.4f}) |"
        )

    # Step 5 評審防禦
    lines.extend(["", "## 五、Step 5 評審防禦補強：L2-Ridge 穩定權重、679 候選池 Recall 與檢定力分析", ""])
    lines.append("### 5.1 L2-Ridge `M2_plus_embed` 前 10 大跨折穩定特徵（7 折 2019–2025）")
    lines.append("| 排名 | 特徵名稱 | 特徵群組 | 跨折平均係數 | 跨折標準差 | 符號一致率 |")
    lines.append("| :---: | :--- | :--- | :---: | :---: | :---: |")
    for idx, rf in enumerate(results["step5_diagnostics"]["ridge_m2_top_features"][:10], 1):
        lines.append(f"| {idx} | `{rf['feature']}` | `{rf['group']}` | {rf['mean_coef']:+.5f} | {rf['std_coef']:.5f} | **{rf['sign_consistency']}** |")

    lines.append("")
    lines.append("### 5.2 679 筆實際交易候選池（M2 Top 20%）之風險模型 Recall 稽核")
    cpool = results["step5_diagnostics"]["candidate_pool_recall"]
    lines.append("| 風險模型 | 門檻 | 候選筆數 | Recall | Specificity | ROC-AUC | 極端劇震 (>=50% RV) 捕獲率 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for hk in ("20d_V3", "5d_S3"):
        for ql in ("P80", "P85"):
            info = cpool[hk][ql]
            s50 = f"{info['severe_50pct_recall']*100:.1f}% (n={info['severe_50pct_n']})" if info["severe_50pct_recall"] is not None else "—"
            lines.append(
                f"| `{hk}` | `{ql}` | {info['n_cand_eval']} | **{info['recall']*100:.1f}%** | "
                f"{info['specificity']*100:.1f}% | **{info['roc_auc']:.4f}** | **{s50}** |"
            )

    lines.append("")
    lines.append("### 5.3 統計檢定力分析（T = 6.40 年，雙尾 α=5%、Power=80% 最小可偵測 Sharpe 差 MDE）")
    lines.append("| 配對比較 | 實測相關係數 ρ | 實測 ΔSR (T-Bill) | 實測 HAC SE | 達 p<0.05 最低 ΔSR | 達 80% 檢定力 MDE |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for pk, pm in results["step5_diagnostics"]["power_analysis"].items():
        lines.append(
            f"| `{pk}` | {pm['corr']:.3f} | {pm['observed_delta_sr']:+.3f} | {pm['se_empirical_hac']:.3f} | "
            f"**{pm['min_diff_p05_emp']:.3f}** (理論 {pm['min_diff_p05_theo']:.3f}) | "
            f"**{pm['mde_power80_emp']:.3f}** (理論 {pm['mde_power80_theo']:.3f}) |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ==================== 7. 主執行流程 ====================
def run_full_stat_significance_suite() -> Dict[str, Any]:
    """執行完整 Pre-Registered 統計顯著性驗證與新實驗 A/B/C/D。"""
    ensure_project_dirs()
    ctx = build_all_strategy_daily_panel()
    panel = ctx["panel"]
    sim_dates = ctx["sim_dates"]
    spx_ret = ctx["spx_ret"]
    rf_daily = ctx["rf_daily"]
    daily_map = ctx["daily_map"]
    stats_map = ctx["stats_map"]
    sig_map = ctx["sig_map"]
    trial_var_d = ctx["trial_sr_var_daily"]
    n_days = len(sim_dates)

    # 輔助：同時計算口徑 1（Rf=0）與口徑 2（3M T-Bill Excess）報酬序列
    exc_map_0: Dict[str, np.ndarray] = {}
    exc_map_t: Dict[str, np.ndarray] = {}
    tot_map_t: Dict[str, np.ndarray] = {}
    for k, ddf in daily_map.items():
        nr = ddf["net_ret"].to_numpy(dtype=np.float64)
        nde = ddf["net_dollar_exposure"].to_numpy(dtype=np.float64)
        tot_t, exc_t = apply_tbill_caliber(nr, nde, rf_daily)
        exc_map_0[k] = nr
        exc_map_t[k] = exc_t
        tot_map_t[k] = tot_t

    spx_exc_0 = exc_map_0["SPX_BuyHold"]
    spx_exc_t = exc_map_t["SPX_BuyHold"]

    # ---- 維度一：策略本身顯著性（T1-1, T1-2, T1-3） ----
    focus_strats = [
        "LO_R4_M2_FullRevised",
        "BN_L1_M2_Embed",
        "BN_R4_M2_FullRevised",
        "LO_L1_M2_Embed",
        "LO_L0_M0_Quant",
        "BN_L0_M0_Quant",
        "LO_R4_M0_QuantVolOnly",
        "LO_R4_M0_PlusSemVeto",
        "SPY_VolTarget_12pct",
        "SPY_Fixed_41pct",
        "Overlay_SPX_Plus_BN_L1",
        "SPX_BuyHold",
    ]
    dim1_0: Dict[str, Any] = {}
    dim1_t: Dict[str, Any] = {}
    for sk in focus_strats:
        for out_dict, r_arr, tot_arr in (
            (dim1_0, exc_map_0[sk], exc_map_0[sk]),
            (dim1_t, exc_map_t[sk], tot_map_t[sk]),
        ):
            eq_m = s6.compute_extended_equity_metrics(pd.Series(tot_arr))
            dsr_sens = {
                f"N{nt}": deflated_sharpe_ratio(r_arr, n_trials=nt, trial_sr_var_daily=trial_var_d)
                for nt in STAT_CFG.dsr_sensitivity_trials
            }
            out_dict[sk] = {
                "total_ann_ret": eq_m["ann_return"],
                "total_ann_vol": eq_m["ann_vol"],
                "total_mdd": eq_m["max_drawdown"],
                "nw_mean": newey_west_mean_test(r_arr),
                "lo_sharpe": lo_sharpe_test(r_arr),
                "bootstrap_sharpe": block_bootstrap_sharpe_ci(r_arr),
                "dsr_n22": dsr_sens[f"N{STAT_CFG.dsr_n_trials}"],
                "dsr_sensitivity": dsr_sens,
            }

    # T1-4：單筆交易勝率二項檢定 ＋ Date-Clustered SE 均值檢定
    dim1_trades: Dict[str, Any] = {}
    sc_rate = STRAT_CFG.stock_cost_bps_one_way / 10_000.0
    hc_rate = STRAT_CFG.spy_hedge_cost_bps_one_way / 10_000.0
    for sk, is_pa in (
        ("LO_R4_M2_FullRevised", False),
        ("LO_R4_M0_QuantVolOnly", False),
        ("BN_L1_M2_Embed", True),
        ("BN_L0_M0_Quant", True),
    ):
        sdf = sig_map[sk]
        tr_df = sdf[sdf["signal"] == 1].copy()
        if is_pa:
            h = np.clip(tr_df["pre_beta_60d"].fillna(1.0).to_numpy(dtype=np.float64), STRAT_CFG.beta_clip_min, STRAT_CFG.beta_clip_max)
            tr_r = tr_df["label_ret_20d"].to_numpy(dtype=np.float64) - h * tr_df["label_spx_ret_20d"].to_numpy(dtype=np.float64) - 2.0 * (sc_rate + h * hc_rate)
        else:
            tr_r = tr_df["label_ret_20d"].to_numpy(dtype=np.float64) - 2.0 * sc_rate
        n_win = int(np.sum(tr_r > 0.0))
        b_res = stats.binomtest(n_win, len(tr_r), p=0.5, alternative="greater")
        dim1_trades[sk] = {
            "n_trades": int(len(tr_r)),
            "n_wins": n_win,
            "win_rate": round(float(n_win / len(tr_r)), 4),
            "binom_p_one_sided": round(float(b_res.pvalue), 6),
            "clustered_mean": date_clustered_mean_test(tr_r, tr_df["event_trading_date"]),
        }

    # T1-5 & T2-4：26 季 RankIC 與 Q5
    dim1_ic = evaluate_quarterly_rankic_and_q5(panel)

    # ---- 維度二：贏過純量價基準（T2-1, T2-2, T2-3, T2-5） ----
    dim2_pairs = [
        ("T2_1_BN_L1_M2_vs_BN_L0_M0", "BN_L1_M2_Embed", "BN_L0_M0_Quant", True),
        ("T2_2_LO_L1_M2_vs_LO_L0_M0", "LO_L1_M2_Embed", "LO_L0_M0_Quant", True),
        ("T2_3_LO_R4_M2_vs_M0_QuantVolOnly", "LO_R4_M2_FullRevised", "LO_R4_M0_QuantVolOnly", True),
        ("T2_3b_LO_R4_M2_vs_M0_PlusSemVeto", "LO_R4_M2_FullRevised", "LO_R4_M0_PlusSemVeto", True),
    ]
    dim2_res: Dict[str, Any] = {}
    for pname, k1, k2, do_mdd in dim2_pairs:
        dim2_res[pname] = {}
        for ck, emap, tmap in (("caliber1_rf0", exc_map_0, exc_map_0), ("caliber2_tbill", exc_map_t, tot_map_t)):
            entry = {
                "ledoit_wolf": ledoit_wolf_sharpe_diff_test(emap[k1], emap[k2]),
                "ret_diff_nw": newey_west_mean_test(emap[k1] - emap[k2]),
            }
            if do_mdd:
                entry["mdd_diff"] = block_bootstrap_mdd_diff(tmap[k1], tmap[k2])
            dim2_res[pname][ck] = entry

    dim2_vol = evaluate_volatility_dm_and_delong()

    # ---- 維度三：贏過大盤與風險對齊大盤（T3-1, T3-2, T3-3, T3-4） ----
    dim3_res: Dict[str, Any] = {}
    for tname, k1, k2 in (
        ("T3_1_LO_R4_vs_SPX", "LO_R4_M2_FullRevised", "SPX_BuyHold"),
        ("T3_2_LO_R4_vs_SPY_VT12", "LO_R4_M2_FullRevised", "SPY_VolTarget_12pct"),
        ("T3_2b_LO_R4_vs_SPY_Fixed41", "LO_R4_M2_FullRevised", "SPY_Fixed_41pct"),
        ("T3_3_Overlay_vs_SPX", "Overlay_SPX_Plus_BN_L1", "SPX_BuyHold"),
    ):
        dim3_res[tname] = {}
        for ck, emap, tmap, mkt_e in (
            ("caliber1_rf0", exc_map_0, exc_map_0, spx_exc_0),
            ("caliber2_tbill", exc_map_t, tot_map_t, spx_exc_t),
        ):
            diff_series = emap[k1] - emap[k2]
            ann_sqrt = float(np.sqrt(QUANT_CFG.trading_days_per_year))
            ir_val = float(np.mean(diff_series) / np.std(diff_series, ddof=1) * ann_sqrt) if np.std(diff_series, ddof=1) > 1e-12 else 0.0
            dim3_res[tname][ck] = {
                "ledoit_wolf": ledoit_wolf_sharpe_diff_test(emap[k1], emap[k2]),
                "ret_diff_nw": newey_west_mean_test(diff_series),
                "info_ratio": round(ir_val, 4),
                "capm": capm_regression_nw(emap[k1], mkt_e),
                "mdd_diff": block_bootstrap_mdd_diff(tmap[k1], tmap[k2]),
            }

    for tname, sk in (
        ("T3_4_BN_L1_CAPM", "BN_L1_M2_Embed"),
        ("T3_4c_BN_L0_M0_CAPM", "BN_L0_M0_Quant"),
        ("T3_1b_LO_R4_M0_CAPM", "LO_R4_M0_QuantVolOnly"),
        ("T3_4b_BN_R4_CAPM", "BN_R4_M2_FullRevised"),
    ):
        dim3_res[tname] = {
            "caliber1_rf0": capm_regression_nw(exc_map_0[sk], spx_exc_0),
            "caliber2_tbill": capm_regression_nw(exc_map_t[sk], spx_exc_t),
        }

    # ---- 新實驗 D + Step 5.1（L2-Ridge 係數） ----
    open_oos, ridge_coef_rows = _train_open_only_models_and_ridge_coefs()
    ohlcv_df = pq.read_table(RAW_MARKET_OHLCV_PATH).to_pandas()
    macro_df = pq.read_table(RAW_MACRO_INDEX_PATH).to_pandas()

    open_specs = [
        ("LO_R4_M2_Open", "long_only", s6.StrategySpec("LO_R4_M2_Open", "pred_open_M2", "pred_open_V20", "pred_open_V5", use_5d_soft_scale=True, use_20d_soft_scale=True, use_semantic_veto=True, use_vol_targeting=True, hedge_mode="beta")),
        ("LO_R4_M0_Open_Quant", "long_only", s6.StrategySpec("LO_R4_M0_Open_Quant", "pred_open_M0", "pred_open_V20", "pred_open_V5", use_5d_soft_scale=True, use_20d_soft_scale=True, use_semantic_veto=False, use_vol_targeting=True, hedge_mode="beta")),
        ("BN_L1_M2_Open", "portable_alpha", s6.StrategySpec("BN_L1_M2_Open", "pred_open_M2", "pred_open_V20", "pred_open_V5", hedge_mode="beta")),
        ("BN_L0_M0_Open", "portable_alpha", s6.StrategySpec("BN_L0_M0_Open", "pred_open_M0", "pred_open_V20", "pred_open_V5", hedge_mode="beta")),
    ]
    exp_d_res: Dict[str, Any] = {}
    open_exc_t: Dict[str, np.ndarray] = {}
    for ok, mode, sp in open_specs:
        sdf_o = s6.assign_three_engine_signals(open_oos, sp)
        ddf_o, st_o = simulate_open_entry_backtest(
            sdf_o, ohlcv_df, macro_df, mode=mode, hedge_mode=sp.hedge_mode, use_vol_targeting=sp.use_vol_targeting, sim_dates_ref=sim_dates
        )
        nr_o = ddf_o["net_ret"].to_numpy(dtype=np.float64)
        _, exc_o_t = apply_tbill_caliber(nr_o, ddf_o["net_dollar_exposure"].to_numpy(dtype=np.float64), rf_daily)
        open_exc_t[ok] = exc_o_t
        exp_d_res[ok] = {
            "stats": st_o,
            "caliber1_rf0": {
                "nw_mean": newey_west_mean_test(nr_o),
                "lo_sharpe": lo_sharpe_test(nr_o),
                "capm": capm_regression_nw(nr_o, spx_exc_0),
            },
            "caliber2_tbill": {
                "nw_mean": newey_west_mean_test(exc_o_t),
                "lo_sharpe": lo_sharpe_test(exc_o_t),
                "capm": capm_regression_nw(exc_o_t, spx_exc_t),
            },
        }
    exp_d_res["LW_LO_R4_M2_Open_vs_SPY_VT12_tbill"] = ledoit_wolf_sharpe_diff_test(open_exc_t["LO_R4_M2_Open"], exc_map_t["SPY_VolTarget_12pct"])
    exp_d_res["LW_BN_L1_M2_Open_vs_M0_Open_tbill"] = ledoit_wolf_sharpe_diff_test(open_exc_t["BN_L1_M2_Open"], open_exc_t["BN_L0_M0_Open"])

    # ---- Step 5.2 & 5.3：候選池風險 Recall 與統計檢定力分析 ----
    cand_recall = evaluate_candidate_pool_risk_recall(panel, sig_map["BN_L1_M2_Embed"])
    power_pairs = {
        "LO_R4_M2_vs_SPX": dim3_res["T3_1_LO_R4_vs_SPX"]["caliber2_tbill"]["ledoit_wolf"],
        "LO_R4_M2_vs_SPY_VT12": dim3_res["T3_2_LO_R4_vs_SPY_VT12"]["caliber2_tbill"]["ledoit_wolf"],
        "LO_R4_M2_vs_M0_QuantVolOnly": dim2_res["T2_3_LO_R4_M2_vs_M0_QuantVolOnly"]["caliber2_tbill"]["ledoit_wolf"],
        "BN_L1_M2_vs_BN_L0_M0": dim2_res["T2_1_BN_L1_M2_vs_BN_L0_M0"]["caliber2_tbill"]["ledoit_wolf"],
        "Overlay_vs_SPX": dim3_res["T3_3_Overlay_vs_SPX"]["caliber2_tbill"]["ledoit_wolf"],
    }
    power_analysis: Dict[str, Any] = {}
    for pk, lw_info in power_pairs.items():
        mde = compute_sharpe_diff_mde(lw_info["corr"], n_days=n_days, empirical_se=lw_info["hac_se"])
        mde["observed_delta_sr"] = lw_info["delta_sr"]
        power_analysis[pk] = mde

    results: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "oos_period": f"{sim_dates[0]} ~ {sim_dates[-1]}",
        "n_days": n_days,
        "irx_ann_mean_pct": ctx["irx_ann_mean_pct"],
        "n_reconstructed_trials_for_dsr": ctx["n_reconstructed_trials"],
        "new_benchmark_stats_rf0": {
            k: stats_map[k]
            for k in ("LO_R4_M0_QuantVolOnly", "LO_R4_M0_PlusSemVeto", "SPY_VolTarget_12pct", "SPY_Fixed_41pct", "Overlay_SPX_Plus_BN_L1")
        },
        "dim1_strategy_significance": {"caliber1_rf0": dim1_0, "caliber2_tbill": dim1_t},
        "dim1_trade_level": dim1_trades,
        "dim1_model_ic": dim1_ic,
        "dim2_vs_quant_baseline": dim2_res,
        "dim2_volatility_dm_delong": dim2_vol,
        "dim3_vs_market": dim3_res,
        "new_exp_d_open_entry": exp_d_res,
        "step5_diagnostics": {
            "ridge_m2_top_features": ridge_coef_rows[:20],
            "candidate_pool_recall": cand_recall,
            "power_analysis": power_analysis,
        },
    }

    STAGE6_STAT_SIG_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_stat_sig_markdown(results, STAGE6_STAT_SIG_MD)
    fig_path = STAGE5_FIGURES_DIR / "fig_stage6_stat_significance.png"
    plot_stat_significance_summary(results, fig_path)
    print(f"[Stage 6 StatSig] JSON：{STAGE6_STAT_SIG_JSON}")
    print(f"[Stage 6 StatSig] MD：{STAGE6_STAT_SIG_MD}")
    print(f"[Stage 6 StatSig] 圖表：{fig_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6 Pre-Registered Statistical Significance Suite")
    parser.add_argument("--fetch-irx-only", action="store_true", help="僅下載 ^IRX 無風險利率至 data/01_raw/risk_free_irx_raw.parquet")
    args = parser.parse_args()
    if args.fetch_irx_only:
        df = fetch_irx_raw_parquet()
        print(f"[IRX] 已就緒：{RAW_RISK_FREE_IRX_PATH}（{len(df)} 筆，{df['date'].iloc[0]} ~ {df['date'].iloc[-1]}）")
        return
    run_full_stat_significance_suite()


if __name__ == "__main__":
    main()
