"""5 日專屬特徵消融（S0–S3）與多模型家族比較引擎（嚴格視窗內時序交叉驗證）。

嚴格遵守 AGENTS.md：
1. 逐年 Expanding Walk-Forward（2019–2025），硬性 5 日 Purge Gap（train_max_exit_5d < test_min_entry）。
2. 所有縮放、補值、極值截斷、Embedding SVD 與模型正則化超參數（alpha / l1_ratio）
   100% 僅在各折訓練視窗內以 TimeSeriesSplit 決定，絕不碰觸測試集與 2025 Post-Cutoff。
3. 同時評估 5 組遞進特徵消融（含緊湊多模態 S1b）× 多模型家族（Ridge / RidgeCV / ElasticNet /
   Huber / LightGBM / XGBoost / Ensembles），完整對照「補齊 5 日特徵前後」之預測成效。
"""

from __future__ import annotations

import importlib
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge
from sklearn.model_selection import TimeSeriesSplit

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    ABLATION_SETS_5D,
    CLOSE_ONLY_FEATURE_GROUPS,
    FEATURE_GROUPS,
    KEY_META_COLUMNS,
    LABEL_COLUMNS,
    MODEL_5D_CFG,
    MODEL_CFG,
    MODEL_DATASET_PATH,
    OOS_PREDICTIONS_5D_PATH,
    QUANT_CFG,
    STAGE5_5D_EXP_METRICS_JSON,
    STAGE5_5D_EXP_REPORT_MD,
    STAGE5_5D_METRICS_JSON,
    STAGE5_FIGURES_DIR,
    ensure_project_dirs,
)
from src.io_utils import atomic_write_parquet

wf_mod = importlib.import_module("src.07_train_walkforward")
bt_mod = importlib.import_module("src.08_backtest_and_explain")
ev5_mod = importlib.import_module("src.10_evaluate_5d_horizon")

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def resolve_5d_ablation_features(
    ablation_name: str,
    exclude_close_only: bool = False,
) -> List[str]:
    """依 5 日消融組別解析特徵清單（Open(t=0) 敏感度測試自動剔除全部 CLOSE_ONLY 群組）。"""
    groups = ABLATION_SETS_5D[ablation_name]
    cols: List[str] = []
    for g in groups:
        if exclude_close_only and g in CLOSE_ONLY_FEATURE_GROUPS:
            continue
        cols.extend(FEATURE_GROUPS[g])
    wf_mod.assert_no_leakage_columns(cols)
    return cols


def fit_select_ridge_ts(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    alpha_grid: Sequence[float],
    n_splits: int = MODEL_5D_CFG.inner_ts_splits,
) -> Tuple[Ridge, float]:
    """僅於訓練視窗內以 TimeSeriesSplit 挑選最佳 L2 正則強度 alpha，零測試集洩漏。"""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    best_alpha = float(alpha_grid[0])
    best_mse = float("inf")
    for alpha in alpha_grid:
        mses: List[float] = []
        for it_tr, it_va in tscv.split(X_tr):
            m = Ridge(alpha=float(alpha), random_state=MODEL_5D_CFG.random_seed)
            m.fit(X_tr[it_tr], y_tr[it_tr])
            pred = m.predict(X_tr[it_va])
            mses.append(float(np.mean((y_tr[it_va] - pred) ** 2)))
        avg_mse = float(np.mean(mses))
        if avg_mse < best_mse:
            best_mse = avg_mse
            best_alpha = float(alpha)

    final_model = Ridge(alpha=best_alpha, random_state=MODEL_5D_CFG.random_seed)
    final_model.fit(X_tr, y_tr)
    return final_model, best_alpha


def fit_select_elasticnet_ts(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    alpha_grid: Sequence[float],
    l1_grid: Sequence[float],
    n_splits: int = MODEL_5D_CFG.inner_ts_splits,
) -> Tuple[ElasticNet, float, float, int]:
    """僅於訓練視窗內以 TimeSeriesSplit 挑選 ElasticNet (alpha, l1_ratio)，回傳非零特徵數。"""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    best_pair = (float(alpha_grid[0]), float(l1_grid[0]))
    best_mse = float("inf")
    for alpha in alpha_grid:
        for l1 in l1_grid:
            mses: List[float] = []
            for it_tr, it_va in tscv.split(X_tr):
                m = ElasticNet(
                    alpha=float(alpha),
                    l1_ratio=float(l1),
                    max_iter=1500,
                    random_state=MODEL_5D_CFG.random_seed,
                )
                m.fit(X_tr[it_tr], y_tr[it_tr])
                pred = m.predict(X_tr[it_va])
                mses.append(float(np.mean((y_tr[it_va] - pred) ** 2)))
            avg_mse = float(np.mean(mses))
            if avg_mse < best_mse:
                best_mse = avg_mse
                best_pair = (float(alpha), float(l1))

    final_model = ElasticNet(
        alpha=best_pair[0],
        l1_ratio=best_pair[1],
        max_iter=2000,
        random_state=MODEL_5D_CFG.random_seed,
    )
    final_model.fit(X_tr, y_tr)
    n_nonzero = int(np.sum(np.abs(final_model.coef_) > 1e-8))
    return final_model, best_pair[0], best_pair[1], n_nonzero


def fit_select_huber_ts(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    alpha_grid: Sequence[float],
    n_splits: int = MODEL_5D_CFG.inner_ts_splits,
) -> Tuple[HuberRegressor, float]:
    """僅於訓練視窗內以 TimeSeriesSplit 挑選穩健線性回歸 HuberRegressor 正則強度。"""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    best_alpha = float(alpha_grid[0])
    best_mse = float("inf")
    for alpha in alpha_grid:
        mses: List[float] = []
        for it_tr, it_va in tscv.split(X_tr):
            m = HuberRegressor(alpha=float(alpha), epsilon=1.35, max_iter=300)
            m.fit(X_tr[it_tr], y_tr[it_tr])
            pred = m.predict(X_tr[it_va])
            mses.append(float(np.mean((y_tr[it_va] - pred) ** 2)))
        avg_mse = float(np.mean(mses))
        if avg_mse < best_mse:
            best_mse = avg_mse
            best_alpha = float(alpha)

    final_model = HuberRegressor(alpha=best_alpha, epsilon=1.35, max_iter=500)
    final_model.fit(X_tr, y_tr)
    return final_model, best_alpha


def run_5d_return_multimodel_walkforward(
    df: pd.DataFrame,
    folds: Sequence[Any],
    feature_cols: Sequence[str],
    target_col: str,
    use_embed_svd: bool,
    prep_mat: Optional[np.ndarray],
    qa_mat: Optional[np.ndarray],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """執行 5 日超額報酬之 8 模型家族 Expanding Walk-Forward 比較。"""
    wf_mod.assert_no_leakage_columns(feature_cols)
    n = len(df)
    model_names = (
        "ridge_fixed",
        "ridge_cv",
        "enet_cv",
        "huber_cv",
        "lgb_5d",
        "xgb_5d",
        "ens_lin",
        "ens_all",
    )
    preds = {m: np.full(n, np.nan, dtype=np.float64) for m in model_names}
    diag: Dict[str, List[Any]] = {
        "ridge_cv_alphas": [],
        "enet_alphas": [],
        "enet_l1_ratios": [],
        "enet_nonzero_feats": [],
        "huber_alphas": [],
    }

    for fold in folds:
        tr, te = fold.train_idx, fold.test_idx
        pre = wf_mod.InWindowPreprocessor(
            use_embed_svd=use_embed_svd,
            n_svd=MODEL_5D_CFG.embed_svd_components_per_section,
        )
        X_tr_tree, X_tr_lin = pre.fit_transform(
            df.iloc[tr][list(feature_cols)],
            prep_mat[tr] if (use_embed_svd and prep_mat is not None) else None,
            qa_mat[tr] if (use_embed_svd and qa_mat is not None) else None,
        )
        X_te_tree, X_te_lin = pre.transform(
            df.iloc[te][list(feature_cols)],
            prep_mat[te] if (use_embed_svd and prep_mat is not None) else None,
            qa_mat[te] if (use_embed_svd and qa_mat is not None) else None,
        )

        # 僅於訓練集 Winsorize 標籤極端值，測試集永遠保留原始真實報酬
        y_tr_raw = df.iloc[tr][target_col].to_numpy(dtype=np.float64)
        lo, hi = np.quantile(y_tr_raw, [MODEL_CFG.winsor_lower_q, MODEL_CFG.winsor_upper_q])
        y_tr = np.clip(y_tr_raw, lo, hi)

        # 1. 固定正則 Ridge (alpha=150，對應原 20d 設定)
        m_rf = Ridge(alpha=MODEL_CFG.ridge_ret_alpha, random_state=MODEL_5D_CFG.random_seed)
        m_rf.fit(X_tr_lin, y_tr)
        p_rf = m_rf.predict(X_te_lin)

        # 2. 視窗內時序 CV 自適應 Ridge
        m_rcv, best_a = fit_select_ridge_ts(X_tr_lin, y_tr, MODEL_5D_CFG.ridge_ret_alpha_grid)
        p_rcv = m_rcv.predict(X_te_lin)
        diag["ridge_cv_alphas"].append(best_a)

        # 3. 視窗內時序 CV 稀疏 ElasticNet
        m_en, en_a, en_l1, nnz = fit_select_elasticnet_ts(
            X_tr_lin, y_tr, MODEL_5D_CFG.enet_ret_alphas, MODEL_5D_CFG.enet_l1_ratios
        )
        p_en = m_en.predict(X_te_lin)
        diag["enet_alphas"].append(en_a)
        diag["enet_l1_ratios"].append(en_l1)
        diag["enet_nonzero_feats"].append(nnz)

        # 4. 視窗內時序 CV 穩健 HuberRegressor
        m_hub, hub_a = fit_select_huber_ts(X_tr_lin, y_tr, MODEL_5D_CFG.huber_alpha_grid)
        p_hub = m_hub.predict(X_te_lin)
        diag["huber_alphas"].append(hub_a)

        # 5. 超淺正則化 LightGBM (depth=2)
        m_lgb = lgb.LGBMRegressor(**MODEL_5D_CFG.lgb_ret_5d_params)
        m_lgb.fit(X_tr_tree, y_tr)
        p_lgb = m_lgb.predict(X_te_tree)

        # 6. 超淺正則化 XGBoost (depth=2)
        m_xgb = xgb.XGBRegressor(**MODEL_5D_CFG.xgb_ret_5d_params)
        m_xgb.fit(X_tr_tree, y_tr)
        p_xgb = m_xgb.predict(X_te_tree)

        preds["ridge_fixed"][te] = p_rf
        preds["ridge_cv"][te] = p_rcv
        preds["enet_cv"][te] = p_en
        preds["huber_cv"][te] = p_hub
        preds["lgb_5d"][te] = p_lgb
        preds["xgb_5d"][te] = p_xgb
        preds["ens_lin"][te] = 0.50 * p_rcv + 0.30 * p_en + 0.20 * p_hub
        preds["ens_all"][te] = 0.40 * p_rcv + 0.20 * p_en + 0.20 * p_lgb + 0.20 * p_xgb

    summary_diag = {
        "n_total_features": int(len(feature_cols) + (2 * MODEL_5D_CFG.embed_svd_components_per_section if use_embed_svd else 0)),
        "ridge_cv_alphas": diag["ridge_cv_alphas"],
        "enet_mean_nonzero_feats": round(float(np.mean(diag["enet_nonzero_feats"])), 1),
        "enet_nonzero_by_fold": diag["enet_nonzero_feats"],
        "huber_alphas": diag["huber_alphas"],
    }
    return preds, summary_diag


def run_5d_vol_multimodel_walkforward(
    df: pd.DataFrame,
    folds: Sequence[Any],
    feature_cols: Sequence[str],
    target_log_rv_col: str,
    use_embed_svd: bool,
    prep_mat: Optional[np.ndarray],
    qa_mat: Optional[np.ndarray],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """執行 5 日事後已實現波動率之 5 模型家族 Expanding Walk-Forward 比較（含 Jensen 偏差校正）。"""
    wf_mod.assert_no_leakage_columns(feature_cols)
    n = len(df)
    model_names = ("ridge_cv", "enet_cv", "lgb_5d", "xgb_5d", "ens_vol")
    preds = {m: np.full(n, np.nan, dtype=np.float64) for m in model_names}
    ridge_alphas: List[float] = []
    enet_nnz: List[int] = []

    def _exp_jensen(pred_log: np.ndarray, resid: np.ndarray) -> np.ndarray:
        adj = float(np.clip(np.var(resid, ddof=1), 0.0, 0.35))
        return np.exp(pred_log + 0.5 * adj)

    for fold in folds:
        tr, te = fold.train_idx, fold.test_idx
        pre = wf_mod.InWindowPreprocessor(
            use_embed_svd=use_embed_svd,
            n_svd=MODEL_5D_CFG.embed_svd_components_per_section,
        )
        X_tr_tree, X_tr_lin = pre.fit_transform(
            df.iloc[tr][list(feature_cols)],
            prep_mat[tr] if (use_embed_svd and prep_mat is not None) else None,
            qa_mat[tr] if (use_embed_svd and qa_mat is not None) else None,
        )
        X_te_tree, X_te_lin = pre.transform(
            df.iloc[te][list(feature_cols)],
            prep_mat[te] if (use_embed_svd and prep_mat is not None) else None,
            qa_mat[te] if (use_embed_svd and qa_mat is not None) else None,
        )
        y_tr = df.iloc[tr][target_log_rv_col].to_numpy(dtype=np.float64)

        m_rcv, best_a = fit_select_ridge_ts(X_tr_lin, y_tr, MODEL_5D_CFG.ridge_vol_alpha_grid)
        p_rcv = _exp_jensen(m_rcv.predict(X_te_lin), y_tr - m_rcv.predict(X_tr_lin))
        ridge_alphas.append(best_a)

        m_en, _, _, nnz = fit_select_elasticnet_ts(
            X_tr_lin, y_tr, MODEL_5D_CFG.enet_vol_alphas, MODEL_5D_CFG.enet_l1_ratios
        )
        p_en = _exp_jensen(m_en.predict(X_te_lin), y_tr - m_en.predict(X_tr_lin))
        enet_nnz.append(nnz)

        m_lgb = lgb.LGBMRegressor(**MODEL_5D_CFG.lgb_vol_5d_params)
        m_lgb.fit(X_tr_tree, y_tr)
        p_lgb = _exp_jensen(m_lgb.predict(X_te_tree), y_tr - m_lgb.predict(X_tr_tree))

        m_xgb = xgb.XGBRegressor(**MODEL_5D_CFG.xgb_vol_5d_params)
        m_xgb.fit(X_tr_tree, y_tr)
        p_xgb = _exp_jensen(m_xgb.predict(X_te_tree), y_tr - m_xgb.predict(X_tr_tree))

        preds["ridge_cv"][te] = p_rcv
        preds["enet_cv"][te] = p_en
        preds["lgb_5d"][te] = p_lgb
        preds["xgb_5d"][te] = p_xgb
        preds["ens_vol"][te] = 0.35 * p_rcv + 0.35 * p_lgb + 0.30 * p_xgb

    diag = {
        "ridge_cv_alphas": ridge_alphas,
        "enet_mean_nonzero_feats": round(float(np.mean(enet_nnz)), 1),
    }
    return preds, diag


def plot_5d_ablation_model_figure(metrics: Dict[str, Any], out_path: Path) -> None:
    """產出 2x2 5 日特徵消融與多模型家族綜合比較圖。"""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    abls = list(ABLATION_SETS_5D.keys())
    abl_short = ["S0\nQuant 5d", "S1\n+LLM", "S1b\n+LLM+ShortMM", "S2\n+Embed", "S3\nFull 5d"]

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.4), dpi=180)
    fig.patch.set_facecolor("white")

    # (a) Task A Return RankIC Heatmap: 5 Ablations x 8 Models
    ax = axes[0, 0]
    ret_models = ["ridge_fixed", "ridge_cv", "enet_cv", "huber_cv", "lgb_5d", "xgb_5d", "ens_lin", "ens_all"]
    ret_m_labels = ["Ridge\n(150)", "Ridge\nTS-CV", "ElasticNet\nTS-CV", "Huber\nTS-CV", "LGB\n(d=2)", "XGB\n(d=2)", "Ens\nLinear", "Ens\nHybrid"]
    mat_ret = np.array(
        [[metrics["ablation_5d_exp"][a]["return_models"][m]["mean_ic"] for m in ret_models] for a in abls],
        dtype=float,
    )
    im = ax.imshow(mat_ret, cmap="RdYlGn", vmin=-0.02, vmax=0.055, aspect="auto")
    ax.set_xticks(np.arange(len(ret_models)))
    ax.set_xticklabels(ret_m_labels, fontsize=7.8)
    ax.set_yticks(np.arange(len(abls)))
    ax.set_yticklabels(abl_short, fontsize=8.3)
    for i in range(len(abls)):
        for j in range(len(ret_models)):
            val = mat_ret[i, j]
            ax.text(j, i, f"{val:+.3f}", ha="center", va="center", fontsize=7.6, color="#111111", fontweight="bold" if val >= 0.03 else "normal")
    ax.set_title("(a) 5d Excess Return: Ablation x Model Quarterly RankIC (OOS)", fontsize=10.2, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    # (b) Task A: Before (20d setup) vs After (5d features + TS-CV Ridge / ElasticNet)
    ax = axes[0, 1]
    x = np.arange(len(abls))
    w = 0.25
    icir_rf = [metrics["ablation_5d_exp"][a]["return_models"]["ridge_fixed"]["icir"] for a in abls]
    icir_rcv = [metrics["ablation_5d_exp"][a]["return_models"]["ridge_cv"]["icir"] for a in abls]
    icir_en = [metrics["ablation_5d_exp"][a]["return_models"]["enet_cv"]["icir"] for a in abls]
    ax.bar(x - w, icir_rf, width=w, color="#8C9BA5", label="Ridge Fixed (alpha=150)")
    ax.bar(x, icir_rcv, width=w, color="#2E86AB", label="Ridge TS-CV (In-Window)")
    ax.bar(x + w, icir_en, width=w, color="#2A9D8F", label="ElasticNet TS-CV (Sparse)")
    for idx in range(len(abls)):
        ax.text(x[idx], icir_rcv[idx] + (0.012 if icir_rcv[idx] >= 0 else -0.025), f"{icir_rcv[idx]:+.2f}", ha="center", fontsize=7.5, color="#1B365D", fontweight="bold")
        ax.text(x[idx] + w, icir_en[idx] + (0.012 if icir_en[idx] >= 0 else -0.025), f"{icir_en[idx]:+.2f}", ha="center", fontsize=7.5, color="#1D6F63")
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(abl_short, fontsize=8.3)
    ax.set_ylabel("Quarterly Return ICIR (OOS 2019-2025)", fontsize=8.8)
    ax.set_title("(b) Effect of In-Window Regularization & Sparsity on 5d Return", fontsize=10.2, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8.0)
    ax.grid(axis="y", alpha=0.25)

    # (c) Task B Volatility QLIKE Heatmap: 5 Ablations x 5 Models (Lower is Better)
    ax = axes[1, 0]
    vol_models = ["ridge_cv", "enet_cv", "lgb_5d", "xgb_5d", "ens_vol"]
    vol_m_labels = ["Ridge\nTS-CV", "ElasticNet\nTS-CV", "LGB\n5d", "XGB\n5d", "Ensemble\nVol"]
    mat_ql = np.array(
        [[metrics["ablation_5d_exp"][a]["vol_models"][m]["qlike"] for m in vol_models] for a in abls],
        dtype=float,
    )
    im2 = ax.imshow(mat_ql, cmap="RdYlGn_r", vmin=float(mat_ql.min()) - 0.005, vmax=float(mat_ql.max()) + 0.005, aspect="auto")
    ax.set_xticks(np.arange(len(vol_models)))
    ax.set_xticklabels(vol_m_labels, fontsize=8.3)
    ax.set_yticks(np.arange(len(abls)))
    ax.set_yticklabels(abl_short, fontsize=8.3)
    for i in range(len(abls)):
        for j in range(len(vol_models)):
            val = mat_ql[i, j]
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", fontsize=8.0, color="#111111", fontweight="bold" if val <= mat_ql.min() + 0.003 else "normal")
    ax.set_title("(c) 5d Volatility QLIKE Loss (Lower is Better, OOS 2019-2025)", fontsize=10.2, fontweight="bold")
    fig.colorbar(im2, ax=ax, fraction=0.04, pad=0.02)

    # (d) Task B Volatility ROC-AUC: Old 5d Setup vs New 5d Feature-Enriched Setup
    ax = axes[1, 1]
    old_map = metrics.get("before_5d_baseline", {})
    comp_labels = ["Quant\n(M0->S0)", "+LLM\n(M1->S1)", "+LLM+ShortMM\n(S1b)", "+Embed\n(M2->S2)", "Full\n(M3->S3)"]
    old_aucs = [
        old_map.get("M0_quant_base", {}).get("vol_auc", np.nan),
        old_map.get("M1_plus_llm", {}).get("vol_auc", np.nan),
        np.nan,
        old_map.get("M2_plus_embed", {}).get("vol_auc", np.nan),
        old_map.get("M3_full_multimodal", {}).get("vol_auc", np.nan),
    ]
    new_aucs = [metrics["ablation_5d_exp"][a]["vol_models"]["ens_vol"]["high_vol_roc_auc"] for a in abls]
    new_qlikes = [metrics["ablation_5d_exp"][a]["vol_models"]["ens_vol"]["qlike"] for a in abls]
    xc = np.arange(len(abls))
    ax.bar(xc - 0.19, [0 if np.isnan(v) else v for v in old_aucs], width=0.36, color="#95A5A6", alpha=0.85, label="Before: 20d Feature Set (Ens)")
    ax.bar(xc + 0.19, new_aucs, width=0.36, color="#C0392B", label="After: +13 5d Features (Ens)")
    for i in range(len(abls)):
        if not np.isnan(old_aucs[i]):
            ax.text(xc[i] - 0.19, old_aucs[i] + 0.002, f"{old_aucs[i]:.4f}", ha="center", va="bottom", fontsize=7.4, color="#555555")
        ax.text(xc[i] + 0.19, new_aucs[i] + 0.002, f"{new_aucs[i]:.4f}\n({new_qlikes[i]:.3f})", ha="center", va="bottom", fontsize=7.2, color="#922B21", fontweight="bold")
    ax.set_ylim(0.76, 0.865)
    ax.set_xticks(xc)
    ax.set_xticklabels(comp_labels, fontsize=8.0)
    ax.set_ylabel("Top-20% High-Vol ROC-AUC (Label: QLIKE)", fontsize=8.5)
    ax.set_title("(d) 5d Volatility Upgrade: Before vs. After 5d Features", fontsize=10.2, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=8.0)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(pad=1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_5d_full_experiment() -> Dict[str, Any]:
    """執行完整 5 日特徵消融與多模型家族比較實驗。"""
    ensure_project_dirs()
    df = pq.read_table(MODEL_DATASET_PATH).to_pandas()
    df = df.sort_values(["event_trading_date", "symbol", "event_id"]).reset_index(drop=True)
    prep_mat, qa_mat = wf_mod.load_aligned_embedding_matrices(df["event_id"].astype(str).tolist())

    folds_5d = wf_mod.generate_walkforward_folds(df, horizon_days=5)
    print(f"[5d Exp] 啟動 5 日專屬消融 × 多模型實驗（5 組消融 × 8 報酬模型 / 5 波動模型，折數={len(folds_5d)}）...")

    out_cols: Dict[str, Any] = {}
    ret_diags: Dict[str, Any] = {}
    vol_diags: Dict[str, Any] = {}

    for abl_name in ABLATION_SETS_5D:
        use_svd = abl_name in ("S2_plus_embed_5d", "S3_full_5d")
        fcols = resolve_5d_ablation_features(abl_name, exclude_close_only=False)
        print(f"  -> 訓練 {abl_name}（表格特徵={len(fcols)}, 視窗內 SVD={use_svd}）...")

        ret_p, r_diag = run_5d_return_multimodel_walkforward(
            df, folds_5d, fcols, "label_excess_ret_5d", use_svd, prep_mat, qa_mat
        )
        for mname, arr in ret_p.items():
            out_cols[f"p5ret_{abl_name}_{mname}"] = arr
        ret_diags[abl_name] = r_diag

        vol_p, v_diag = run_5d_vol_multimodel_walkforward(
            df, folds_5d, fcols, "label_log_rv_5d", use_svd, prep_mat, qa_mat
        )
        for mname, arr in vol_p.items():
            out_cols[f"p5vol_{abl_name}_{mname}"] = arr
        vol_diags[abl_name] = v_diag

    # Open(t=0) 敏感度對照（自動剔除所有 CLOSE_ONLY_FEATURE_GROUPS）
    for abl_name in ("S0_quant_5d", "S1b_llm_short_mm_5d", "S3_full_5d"):
        use_svd = abl_name == "S3_full_5d"
        fcols_open = resolve_5d_ablation_features(abl_name, exclude_close_only=True)
        ret_open, _ = run_5d_return_multimodel_walkforward(
            df, folds_5d, fcols_open, "label_open_excess_ret_5d", use_svd, prep_mat, qa_mat
        )
        for mname in ("ridge_cv", "enet_cv", "ens_lin"):
            out_cols[f"p5open_{abl_name}_{mname}"] = ret_open[mname]

    keep_cols = [
        *KEY_META_COLUMNS,
        "pre_vix_close",
        "pre_rv_5d",
        "pre_rv_20d",
        "pre_hl_range_5d",
        "event_day_hl_range",
        "optimism_score",
        "ambiguity_score",
        *LABEL_COLUMNS,
    ]
    oos_df = pd.concat([df[keep_cols], pd.DataFrame(out_cols, index=df.index)], axis=1)
    ev_dt = pd.to_datetime(oos_df["event_trading_date"])
    oos_df["cal_year"] = ev_dt.dt.year
    oos_df["cal_quarter"] = ev_dt.dt.quarter
    oos_df = oos_df[oos_df["cal_year"].isin(MODEL_CFG.oos_test_years)].reset_index(drop=True)

    pred_cols = list(out_cols.keys())
    assert not oos_df[pred_cols].isna().any().any(), "5d 實驗預測表含 NaN！"
    assert np.isfinite(oos_df[pred_cols].to_numpy(dtype=float)).all(), "5d 實驗預測表含 Inf！"
    atomic_write_parquet(oos_df, OOS_PREDICTIONS_5D_PATH)

    # ---- 評估彙整（全 OOS 2019–2025 + 獨立 2025 Post-Cutoff） ----
    post_2025 = oos_df[oos_df["cal_year"] >= QUANT_CFG.post_cutoff_start_year].copy()
    ablation_res: Dict[str, Any] = {}
    post_2025_res: Dict[str, Any] = {}

    ret_model_names = ("ridge_fixed", "ridge_cv", "enet_cv", "huber_cv", "lgb_5d", "xgb_5d", "ens_lin", "ens_all")
    vol_model_names = ("ridge_cv", "enet_cv", "lgb_5d", "xgb_5d", "ens_vol")

    for abl_name in ABLATION_SETS_5D:
        r_eval = {
            m: bt_mod.compute_quarterly_rank_ic(oos_df, f"p5ret_{abl_name}_{m}", "label_excess_ret_5d")
            for m in ret_model_names
        }
        v_eval = {
            m: bt_mod.evaluate_volatility_predictions(oos_df, f"p5vol_{abl_name}_{m}", "label_rv_5d")
            for m in vol_model_names
        }
        ext_cap = ev5_mod.compute_extreme_vol_capture(oos_df, f"p5vol_{abl_name}_ens_vol", "label_rv_5d")
        q_rcv = ev5_mod.compute_decile_summary(oos_df, f"p5ret_{abl_name}_ridge_cv", "label_excess_ret_5d", n_bins=5)
        q_en = ev5_mod.compute_decile_summary(oos_df, f"p5ret_{abl_name}_enet_cv", "label_excess_ret_5d", n_bins=5)

        ablation_res[abl_name] = {
            "return_diag": ret_diags[abl_name],
            "vol_diag": vol_diags[abl_name],
            "return_models": r_eval,
            "vol_models": v_eval,
            "extreme_vol_60pct": ext_cap,
            "quintiles_ridge_cv": q_rcv,
            "quintiles_enet_cv": q_en,
        }

        post_2025_res[abl_name] = {
            "return_models": {
                m: bt_mod.compute_quarterly_rank_ic(post_2025, f"p5ret_{abl_name}_{m}", "label_excess_ret_5d")
                for m in ret_model_names
            },
            "vol_models": {
                m: bt_mod.evaluate_volatility_predictions(post_2025, f"p5vol_{abl_name}_{m}", "label_rv_5d")
                for m in vol_model_names
            },
        }

    open_res = {
        abl: {
            m: bt_mod.compute_quarterly_rank_ic(oos_df, f"p5open_{abl}_{m}", "label_open_excess_ret_5d")
            for m in ("ridge_cv", "enet_cv", "ens_lin")
        }
        for abl in ("S0_quant_5d", "S1b_llm_short_mm_5d", "S3_full_5d")
    }

    # 讀取補齊特徵前的 5d 基準數據作為直接 Before/After 對照
    before_5d: Dict[str, Any] = {}
    if STAGE5_5D_METRICS_JSON.exists():
        old_j = json.loads(STAGE5_5D_METRICS_JSON.read_text(encoding="utf-8"))
        for k, v in old_j.get("ablation_5d", {}).items():
            before_5d[k] = {
                "ret_ic": v["rank_ic"]["mean_ic"],
                "ret_icir": v["rank_ic"]["icir"],
                "vol_qlike": v["volatility_ens"]["qlike"],
                "vol_rank_ic": v["volatility_ens"]["rank_ic"],
                "vol_auc": v["volatility_ens"]["high_vol_roc_auc"],
                "vol_ext_cap": v["extreme_vol_60pct"]["pct_flagged_top20"],
            }

    metrics: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "oos_n_events": int(len(oos_df)),
        "post_cutoff_2025_n_events": int(len(post_2025)),
        "before_5d_baseline": before_5d,
        "ablation_5d_exp": ablation_res,
        "post_cutoff_2025_5d_exp": post_2025_res,
        "open_entry_5d_exp": open_res,
    }

    STAGE5_5D_EXP_METRICS_JSON.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    fig_path = STAGE5_FIGURES_DIR / "fig_5d_ablation_models.png"
    plot_5d_ablation_model_figure(metrics, fig_path)
    write_5d_exp_report(metrics, STAGE5_5D_EXP_REPORT_MD)

    print(f"[5d Exp] 完整 OOS 預測表：{OOS_PREDICTIONS_5D_PATH} ({len(oos_df):,} x {oos_df.shape[1]})")
    print(f"[5d Exp] 指標 JSON：{STAGE5_5D_EXP_METRICS_JSON}")
    print(f"[5d Exp] 報告 MD：{STAGE5_5D_EXP_REPORT_MD}")
    print(f"[5d Exp] 圖表：{fig_path}")
    return metrics


def write_5d_exp_report(m: Dict[str, Any], md_path: Path) -> None:
    """輸出 5 日專屬特徵消融與多模型比較完整報告（Markdown）。"""
    lines: List[str] = [
        "# 法說會後 5 日預測專題實驗：短週期特徵補齊 × 消融實驗 × 多模型家族比較",
        "",
        f"- **產出時間 (UTC)**：`{m['generated_at_utc']}`",
        f"- **嚴格 OOS 樣本**：`2019–2025` 日曆年共 `{m['oos_n_events']:,}` 場（2025 Post-Cutoff 共 `{m['post_cutoff_2025_n_events']}` 場），硬性 `5d Purge Gap`。",
        "- **視窗內防洩漏選優**：`Ridge TS-CV`、`ElasticNet TS-CV`、`Huber TS-CV` 所有正則化參數皆僅在各折訓練視窗內以 4-fold `TimeSeriesSplit` 決定。",
        "",
        "## 一、任務 A（5 日超額報酬）：5 組特徵消融 × 8 模型家族（OOS 2019–2025 季度平均 RankIC / ICIR）",
        "",
        "| 消融組別（特徵數） | `Ridge(150)` | `Ridge TS-CV` | `ElasticNet` (非零數) | `Huber TS-CV` | `LGB(d=2)` | `XGB(d=2)` | `Ens Linear` | `Ens Hybrid` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for abl, d in m["ablation_5d_exp"].items():
        rm = d["return_models"]
        diag = d["return_diag"]
        lines.append(
            f"| `{abl}` ({diag['n_total_features']}) | "
            f"{rm['ridge_fixed']['mean_ic']:+.4f} ({rm['ridge_fixed']['icir']:+.2f}) | "
            f"**{rm['ridge_cv']['mean_ic']:+.4f}** ({rm['ridge_cv']['icir']:+.2f}) | "
            f"**{rm['enet_cv']['mean_ic']:+.4f}** ({rm['enet_cv']['icir']:+.2f}, {diag['enet_mean_nonzero_feats']:.0f}) | "
            f"{rm['huber_cv']['mean_ic']:+.4f} ({rm['huber_cv']['icir']:+.2f}) | "
            f"{rm['lgb_5d']['mean_ic']:+.4f} ({rm['lgb_5d']['icir']:+.2f}) | "
            f"{rm['xgb_5d']['mean_ic']:+.4f} ({rm['xgb_5d']['icir']:+.2f}) | "
            f"**{rm['ens_lin']['mean_ic']:+.4f}** ({rm['ens_lin']['icir']:+.2f}) | "
            f"{rm['ens_all']['mean_ic']:+.4f} ({rm['ens_all']['icir']:+.2f}) |"
        )

    lines.extend(
        [
            "",
            "## 二、任務 B（5 日事後已實現波動率）：5 組特徵消融 × 5 模型家族（OOS 2019–2025）",
            "",
            "| 消融組別 | `Ridge TS-CV` (QLIKE/AUC) | `ElasticNet` (QLIKE/AUC) | `LGB 5d` (QLIKE/AUC) | `XGB 5d` (QLIKE/AUC) | **`Ens Vol` (QLIKE / IC / AUC / Top20倍數)** | 極端波動(>=60%)捕捉 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for abl, d in m["ablation_5d_exp"].items():
        vm = d["vol_models"]
        ev = vm["ens_vol"]
        ext = d["extreme_vol_60pct"]
        lines.append(
            f"| `{abl}` | "
            f"{vm['ridge_cv']['qlike']:.4f} / {vm['ridge_cv']['high_vol_roc_auc']:.4f} | "
            f"{vm['enet_cv']['qlike']:.4f} / {vm['enet_cv']['high_vol_roc_auc']:.4f} | "
            f"{vm['lgb_5d']['qlike']:.4f} / {vm['lgb_5d']['high_vol_roc_auc']:.4f} | "
            f"{vm['xgb_5d']['qlike']:.4f} / {vm['xgb_5d']['high_vol_roc_auc']:.4f} | "
            f"**{ev['qlike']:.4f}** / {ev['rank_ic']:+.4f} / **{ev['high_vol_roc_auc']:.4f}** / {ev['pred_top20_vs_bot20_rv_ratio']:.2f}x | "
            f"{ext['pct_flagged_top20']*100:.1f}% (n={ext['n_extreme']}) |"
        )

    lines.extend(
        [
            "",
            "## 三、2025 Post-Cutoff 獨立期間（`n=223`）表現檢驗",
            "",
            "| 消融組別 | 報酬 `Ridge TS-CV` IC | 報酬 `ElasticNet` IC | 報酬 `Ens Lin` IC | 波動 `Ens Vol` QLIKE | 波動 `Ens Vol` RankIC | 波動 `Ens Vol` ROC-AUC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for abl, p25 in m["post_cutoff_2025_5d_exp"].items():
        rm = p25["return_models"]
        ev = p25["vol_models"]["ens_vol"]
        lines.append(
            f"| `{abl}` | {rm['ridge_cv']['mean_ic']:+.4f} | {rm['enet_cv']['mean_ic']:+.4f} | "
            f"**{rm['ens_lin']['mean_ic']:+.4f}** | **{ev['qlike']:.4f}** | {ev['rank_ic']:+.4f} | **{ev['high_vol_roc_auc']:.4f}** |"
        )

    if m.get("before_5d_baseline"):
        lines.extend(
            [
                "",
                "## 四、補齊 5 日特徵前後直接對照（沿用 20d 設定 vs. 5d 專屬特徵＋視窗內自適應模型）",
                "",
                "| 對照組 | 補齊前 報酬 IC / ICIR | 補齊後 `Ridge TS-CV` IC / ICIR | 補齊後 `ElasticNet` IC / ICIR | 補齊前 波動 QLIKE / AUC | 補齊後 `Ens Vol` QLIKE / AUC |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        pairs = [
            ("Quant (`M0 -> S0`)", "M0_quant_base", "S0_quant_5d"),
            ("+LLM (`M1 -> S1`)", "M1_plus_llm", "S1_plus_llm_5d"),
            ("+Embed (`M2 -> S2`)", "M2_plus_embed", "S2_plus_embed_5d"),
            ("Full (`M3 -> S3`)", "M3_full_multimodal", "S3_full_5d"),
        ]
        for label, old_k, new_k in pairs:
            o = m["before_5d_baseline"][old_k]
            n = m["ablation_5d_exp"][new_k]
            rc = n["return_models"]["ridge_cv"]
            en = n["return_models"]["enet_cv"]
            ev = n["vol_models"]["ens_vol"]
            lines.append(
                f"| {label} | {o['ret_ic']:+.4f} / {o['ret_icir']:+.3f} | "
                f"**{rc['mean_ic']:+.4f}** / **{rc['icir']:+.3f}** | "
                f"**{en['mean_ic']:+.4f}** / **{en['icir']:+.3f}** | "
                f"{o['vol_qlike']:.4f} / {o['vol_auc']:.4f} | "
                f"**{ev['qlike']:.4f}** / **{ev['high_vol_roc_auc']:.4f}** |"
            )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run_5d_full_experiment()
