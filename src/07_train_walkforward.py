"""Stage 5A：嚴格 Expanding Walk-Forward 雙任務建模與消融實驗引擎。

嚴格遵守 AGENTS.md：
1. 逐年 Expanding Walk-Forward（2019–2025），每個 Fold 強制 Purge Gap（Train 出場日 < Test 進場日）。
2. 所有縮放、補值、極值截斷與 Embedding SVD 嚴格僅在訓練視窗內 fit，絕不碰觸驗證／測試集。
3. 2025 年為嚴格 Post-Cutoff 獨立驗收集，全程不參與任何超參數調整。
4. 產出 4 組消融實驗（M0 -> M1 -> M2 -> M3）與 10日／Open(t=0) 敏感度對照之樣本外預測表。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.config import (
    ABLATION_SETS,
    FEATURE_GROUPS,
    KEY_META_COLUMNS,
    LABEL_COLUMNS,
    MODEL_CFG,
    MODEL_DATASET_PATH,
    OOS_PREDICTIONS_PATH,
    SECTION_EMBEDDINGS_PATH,
    ensure_project_dirs,
)
from src.io_utils import atomic_write_parquet


@dataclass(frozen=True)
class WalkForwardFold:
    """單一 Expanding Walk-Forward 切分折資訊。"""

    test_year: int
    horizon_days: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_max_exit_date: str
    test_min_entry_date: str


def assert_no_leakage_columns(feature_cols: Sequence[str]) -> None:
    """Fail-Fast 檢查：嚴禁鍵值、時間索引或任何 label_* 欄位混入特徵矩陣。"""
    fset = set(feature_cols)
    key_overlap = fset & set(KEY_META_COLUMNS)
    label_overlap = fset & set(LABEL_COLUMNS)
    prefix_leak = [c for c in feature_cols if c.startswith("label_")]
    if key_overlap or label_overlap or prefix_leak:
        raise ValueError(
            f"偵測到特徵洩漏欄位！keys={key_overlap}, labels={label_overlap}, label_prefix={prefix_leak}"
        )


def resolve_ablation_features(
    ablation_name: str,
    exclude_close_only: bool = False,
) -> List[str]:
    """依消融組別名稱解析特徵欄位清單（Open(t=0) 測試時自動剔除 event_day_close_only）。"""
    groups = ABLATION_SETS[ablation_name]
    cols: List[str] = []
    for g in groups:
        if exclude_close_only and g == "event_day_close_only":
            continue
        cols.extend(FEATURE_GROUPS[g])
    assert_no_leakage_columns(cols)
    return cols


def generate_walkforward_folds(
    df: pd.DataFrame,
    horizon_days: int = 20,
    test_years: Sequence[int] = MODEL_CFG.oos_test_years,
) -> List[WalkForwardFold]:
    """依事件實際交易日之『日曆年份 (calendar year)』建立嚴格遵守 Purge Gap 的 Expanding Walk-Forward 折。

    註：原始資料之 `year` 欄位為公司會計年度（Fiscal Year，如 NVDA FY2025 Q1 發生於 2024-05），
    Walk-Forward 切分必須嚴格依 `event_trading_date` 對應之日曆年份，杜絕跨年度時間重疊與知識截止日錯置。
    """
    exit_col = f"post_{horizon_days}d_date"
    if exit_col not in df.columns:
        raise ValueError(f"資料表缺少出場日欄位：{exit_col}")

    cal_year = pd.to_datetime(df["event_trading_date"]).dt.year
    folds: List[WalkForwardFold] = []
    for yr in test_years:
        test_mask = cal_year == yr
        if not test_mask.any():
            continue
        test_min_entry = str(df.loc[test_mask, "event_trading_date"].min())
        # 硬性 Purge Gap：訓練集每筆樣本的「標籤出場日」必須嚴格早於測試集首筆進場日
        train_mask = (cal_year < yr) & (df[exit_col] < test_min_entry)
        if not train_mask.any():
            raise RuntimeError(f"測試日曆年份 {yr} 經過 Purge Gap 後訓練樣本為空！")

        train_max_exit = str(df.loc[train_mask, exit_col].max())
        assert train_max_exit < test_min_entry, (
            f"Purge Gap 違反！yr={yr}, train_max_exit={train_max_exit} >= test_min_entry={test_min_entry}"
        )

        folds.append(
            WalkForwardFold(
                test_year=int(yr),
                horizon_days=horizon_days,
                train_idx=np.flatnonzero(train_mask.to_numpy()),
                test_idx=np.flatnonzero(test_mask.to_numpy()),
                train_max_exit_date=train_max_exit,
                test_min_entry_date=test_min_entry,
            )
        )
    return folds


def load_aligned_embedding_matrices(
    event_ids: Sequence[str],
    embed_path: Path = SECTION_EMBEDDINGS_PATH,
) -> Tuple[np.ndarray, np.ndarray]:
    """讀取區段級 Embedding 並嚴格對齊主特徵表 event_id 順序，回傳 (prep_mat, qa_mat)。"""
    sec_df = pq.read_table(embed_path, columns=["event_id", "section", "embedding"]).to_pandas()
    prep_map: Dict[str, np.ndarray] = {}
    qa_map: Dict[str, np.ndarray] = {}
    for row in sec_df.itertuples(index=False):
        vec = np.asarray(row.embedding, dtype=np.float32)
        if row.section == "prep":
            prep_map[str(row.event_id)] = vec
        elif row.section == "qa":
            qa_map[str(row.event_id)] = vec

    dim = len(next(iter(prep_map.values())))
    n = len(event_ids)
    prep_mat = np.zeros((n, dim), dtype=np.float32)
    qa_mat = np.zeros((n, dim), dtype=np.float32)
    for i, eid in enumerate(event_ids):
        if eid in prep_map:
            prep_mat[i] = prep_map[eid]
        if eid in qa_map:
            qa_mat[i] = qa_map[eid]
    return prep_mat, qa_mat


class InWindowPreprocessor:
    """嚴格視窗內擬合之前處理器（Winsorize + Median Impute + StandardScaler + Embedding SVD）。"""

    def __init__(self, use_embed_svd: bool = False, n_svd: int = MODEL_CFG.embed_svd_components_per_section) -> None:
        self.use_embed_svd = use_embed_svd
        self.n_svd = n_svd
        self.lower_: Optional[np.ndarray] = None
        self.upper_: Optional[np.ndarray] = None
        self.imputer_: Optional[SimpleImputer] = None
        self.scaler_: Optional[StandardScaler] = None
        self.svd_prep_: Optional[TruncatedSVD] = None
        self.svd_qa_: Optional[TruncatedSVD] = None
        self.feature_names_: List[str] = []

    def fit_transform(
        self,
        X_train_df: pd.DataFrame,
        prep_train: Optional[np.ndarray] = None,
        qa_train: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """僅在訓練視窗上擬合所有統計量，回傳 (X_tree_train, X_linear_train)。"""
        arr = X_train_df.to_numpy(dtype=np.float64)
        self.lower_ = np.nanquantile(arr, MODEL_CFG.winsor_lower_q, axis=0)
        self.upper_ = np.nanquantile(arr, MODEL_CFG.winsor_upper_q, axis=0)
        clipped = np.clip(arr, self.lower_, self.upper_)

        self.feature_names_ = list(X_train_df.columns)
        if self.use_embed_svd:
            if prep_train is None or qa_train is None:
                raise ValueError("啟用 use_embed_svd 時必須提供 prep_train 與 qa_train。")
            self.svd_prep_ = TruncatedSVD(n_components=self.n_svd, random_state=MODEL_CFG.random_seed)
            self.svd_qa_ = TruncatedSVD(n_components=self.n_svd, random_state=MODEL_CFG.random_seed)
            z_prep = self.svd_prep_.fit_transform(prep_train)
            z_qa = self.svd_qa_.fit_transform(qa_train)
            clipped = np.hstack([clipped, z_prep, z_qa])
            self.feature_names_.extend([f"emb_prep_svd_{k}" for k in range(self.n_svd)])
            self.feature_names_.extend([f"emb_qa_svd_{k}" for k in range(self.n_svd)])

        self.imputer_ = SimpleImputer(strategy="median")
        self.scaler_ = StandardScaler()
        x_imp = self.imputer_.fit_transform(clipped)
        x_scaled = self.scaler_.fit_transform(x_imp)
        return clipped, x_scaled

    def transform(
        self,
        X_test_df: pd.DataFrame,
        prep_test: Optional[np.ndarray] = None,
        qa_test: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """以訓練視窗擬合之參數轉換測試視窗，絕不重算任何統計量。"""
        assert self.lower_ is not None and self.upper_ is not None
        assert self.imputer_ is not None and self.scaler_ is not None
        arr = X_test_df.to_numpy(dtype=np.float64)
        clipped = np.clip(arr, self.lower_, self.upper_)

        if self.use_embed_svd:
            assert self.svd_prep_ is not None and self.svd_qa_ is not None
            assert prep_test is not None and qa_test is not None
            z_prep = self.svd_prep_.transform(prep_test)
            z_qa = self.svd_qa_.transform(qa_test)
            clipped = np.hstack([clipped, z_prep, z_qa])

        x_imp = self.imputer_.transform(clipped)
        x_scaled = self.scaler_.transform(x_imp)
        return clipped, x_scaled


def run_return_task_walkforward(
    df: pd.DataFrame,
    folds: Sequence[WalkForwardFold],
    feature_cols: Sequence[str],
    target_col: str,
    use_embed_svd: bool,
    prep_mat: Optional[np.ndarray],
    qa_mat: Optional[np.ndarray],
) -> Dict[str, np.ndarray]:
    """對單一消融組別執行 PEAD 超額報酬 Expanding Walk-Forward（Ridge + LightGBM + XGBoost + Ensemble）。"""
    assert_no_leakage_columns(feature_cols)
    n = len(df)
    preds = {
        "ridge": np.full(n, np.nan, dtype=np.float64),
        "lgb": np.full(n, np.nan, dtype=np.float64),
        "xgb": np.full(n, np.nan, dtype=np.float64),
        "ens": np.full(n, np.nan, dtype=np.float64),
    }

    for fold in folds:
        tr, te = fold.train_idx, fold.test_idx
        pre = InWindowPreprocessor(use_embed_svd=use_embed_svd)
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

        # 僅於訓練集 Winsorize 標籤極端值，測試集永遠保留真實原始標籤
        y_tr_raw = df.iloc[tr][target_col].to_numpy(dtype=np.float64)
        y_lo, y_hi = np.quantile(y_tr_raw, [MODEL_CFG.winsor_lower_q, MODEL_CFG.winsor_upper_q])
        y_tr = np.clip(y_tr_raw, y_lo, y_hi)

        # 1. Ridge 基準線性模型
        m_ridge = Ridge(alpha=MODEL_CFG.ridge_ret_alpha, random_state=MODEL_CFG.random_seed)
        m_ridge.fit(X_tr_lin, y_tr)
        p_ridge = m_ridge.predict(X_te_lin)

        # 2. LightGBM 淺樹 Huber 模型
        m_lgb = lgb.LGBMRegressor(**MODEL_CFG.lgb_ret_params)
        m_lgb.fit(X_tr_tree, y_tr)
        p_lgb = m_lgb.predict(X_te_tree)

        # 3. XGBoost 淺樹 Pseudo-Huber 模型
        m_xgb = xgb.XGBRegressor(**MODEL_CFG.xgb_ret_params)
        m_xgb.fit(X_tr_tree, y_tr)
        p_xgb = m_xgb.predict(X_te_tree)

        preds["ridge"][te] = p_ridge
        preds["lgb"][te] = p_lgb
        preds["xgb"][te] = p_xgb
        # 多樣化弱學習器固定權重集成（無任何測試集調參）
        preds["ens"][te] = 0.40 * p_lgb + 0.40 * p_xgb + 0.20 * p_ridge

    return preds


def run_volatility_task_walkforward(
    df: pd.DataFrame,
    folds: Sequence[WalkForwardFold],
    feature_cols: Sequence[str],
    target_log_rv_col: str,
    use_embed_svd: bool,
    prep_mat: Optional[np.ndarray],
    qa_mat: Optional[np.ndarray],
) -> Dict[str, np.ndarray]:
    """對單一消融組別執行事後已實現波動率 Expanding Walk-Forward（預測 log_rv 再指數還原並含 Jensen 修正）。"""
    assert_no_leakage_columns(feature_cols)
    n = len(df)
    preds = {
        "ridge": np.full(n, np.nan, dtype=np.float64),
        "lgb": np.full(n, np.nan, dtype=np.float64),
        "ens": np.full(n, np.nan, dtype=np.float64),
    }

    for fold in folds:
        tr, te = fold.train_idx, fold.test_idx
        pre = InWindowPreprocessor(use_embed_svd=use_embed_svd)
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

        m_ridge = Ridge(alpha=MODEL_CFG.ridge_vol_alpha, random_state=MODEL_CFG.random_seed)
        m_ridge.fit(X_tr_lin, y_tr)
        resid_r = y_tr - m_ridge.predict(X_tr_lin)
        # 嚴格於訓練視窗估計殘差變異，對 log-RV 指數還原作 Jensen 偏差校正（E[sigma^2] 無偏）
        adj_r = float(np.clip(np.var(resid_r, ddof=1), 0.0, 0.25))
        p_ridge = np.exp(m_ridge.predict(X_te_lin) + 0.5 * adj_r)

        m_lgb = lgb.LGBMRegressor(**MODEL_CFG.lgb_vol_params)
        m_lgb.fit(X_tr_tree, y_tr)
        resid_l = y_tr - m_lgb.predict(X_tr_tree)
        adj_l = float(np.clip(np.var(resid_l, ddof=1), 0.0, 0.25))
        p_lgb = np.exp(m_lgb.predict(X_te_tree) + 0.5 * adj_l)

        preds["ridge"][te] = p_ridge
        preds["lgb"][te] = p_lgb
        preds["ens"][te] = 0.50 * p_lgb + 0.50 * p_ridge

    return preds


def run_stage5_training() -> pd.DataFrame:
    """執行全部消融組別與敏感度實驗之 Walk-Forward 訓練，儲存 OOS 預測表。"""
    ensure_project_dirs()
    df = pq.read_table(MODEL_DATASET_PATH).to_pandas()
    df = df.sort_values(["event_trading_date", "symbol", "event_id"]).reset_index(drop=True)
    prep_mat, qa_mat = load_aligned_embedding_matrices(df["event_id"].astype(str).tolist())

    folds_20d = generate_walkforward_folds(df, horizon_days=20)
    folds_10d = generate_walkforward_folds(df, horizon_days=10)
    folds_5d = generate_walkforward_folds(df, horizon_days=5)
    print(f"[Stage 5A] 已建立 20d / 5d Walk-Forward 折數={len(folds_20d)}（OOS 2019–2025），全部通過 Purge Gap 驗證：")
    for f20, f5 in zip(folds_20d, folds_5d):
        print(
            f"  Fold {f20.test_year}: 20d train={len(f20.train_idx):,} (exit<={f20.train_max_exit_date}) | "
            f"5d train={len(f5.train_idx):,} (exit<={f5.train_max_exit_date}) "
            f"-> test={len(f20.test_idx):,} (entry>={f20.test_min_entry_date})"
        )

    out_cols: Dict[str, Any] = {}

    # 1. 主基準 20d Close(t=0) 雙任務：4 組消融（M0, M1, M2, M3）
    for abl_name in ABLATION_SETS:
        use_svd = abl_name in ("M2_plus_embed", "M3_full_multimodal")
        fcols = resolve_ablation_features(abl_name, exclude_close_only=False)
        print(f"[Stage 5A] 訓練 20d 消融組 {abl_name}（基礎特徵={len(fcols)}, 視窗內 SVD={use_svd}）...")

        ret_p = run_return_task_walkforward(
            df, folds_20d, fcols, "label_excess_ret_20d", use_svd, prep_mat, qa_mat
        )
        for mname, arr in ret_p.items():
            out_cols[f"pred_ret20_{abl_name}_{mname}"] = arr

        vol_p = run_volatility_task_walkforward(
            df, folds_20d, fcols, "label_log_rv_20d", use_svd, prep_mat, qa_mat
        )
        for mname, arr in vol_p.items():
            out_cols[f"pred_rv20_{abl_name}_{mname}"] = arr

    # 2. 敏感度對照 A：10d 持有期（M0 vs M3）
    for abl_name in ("M0_quant_base", "M3_full_multimodal"):
        use_svd = abl_name == "M3_full_multimodal"
        fcols = resolve_ablation_features(abl_name, exclude_close_only=False)
        ret10 = run_return_task_walkforward(
            df, folds_10d, fcols, "label_excess_ret_10d", use_svd, prep_mat, qa_mat
        )
        vol10 = run_volatility_task_walkforward(
            df, folds_10d, fcols, "label_log_rv_10d", use_svd, prep_mat, qa_mat
        )
        out_cols[f"pred_ret10_{abl_name}_ridge"] = ret10["ridge"]
        out_cols[f"pred_ret10_{abl_name}_ens"] = ret10["ens"]
        out_cols[f"pred_rv10_{abl_name}_ridge"] = vol10["ridge"]
        out_cols[f"pred_rv10_{abl_name}_ens"] = vol10["ens"]

    # 3. 敏感度對照 B：Open(t=0) 進場點（嚴格排除 event_day_close_only！）
    for abl_name in ("M0_quant_base", "M3_full_multimodal"):
        use_svd = abl_name == "M3_full_multimodal"
        fcols_open = resolve_ablation_features(abl_name, exclude_close_only=True)
        ret_open = run_return_task_walkforward(
            df, folds_20d, fcols_open, "label_open_excess_ret_20d", use_svd, prep_mat, qa_mat
        )
        out_cols[f"pred_open_ret20_{abl_name}_ridge"] = ret_open["ridge"]
        out_cols[f"pred_open_ret20_{abl_name}_ens"] = ret_open["ens"]

    # 4. 5 日持有期完整雙任務消融（M0, M1, M2, M3）＋ Open(t=0) 敏感度對照（硬性 5d Purge Gap）
    for abl_name in ABLATION_SETS:
        use_svd = abl_name in ("M2_plus_embed", "M3_full_multimodal")
        fcols = resolve_ablation_features(abl_name, exclude_close_only=False)
        print(f"[Stage 5A] 訓練 5d 消融組 {abl_name}（基礎特徵={len(fcols)}, 視窗內 SVD={use_svd}）...")

        ret5 = run_return_task_walkforward(
            df, folds_5d, fcols, "label_excess_ret_5d", use_svd, prep_mat, qa_mat
        )
        for mname, arr in ret5.items():
            out_cols[f"pred_ret5_{abl_name}_{mname}"] = arr

        vol5 = run_volatility_task_walkforward(
            df, folds_5d, fcols, "label_log_rv_5d", use_svd, prep_mat, qa_mat
        )
        for mname, arr in vol5.items():
            out_cols[f"pred_rv5_{abl_name}_{mname}"] = arr

    for abl_name in ("M0_quant_base", "M3_full_multimodal"):
        use_svd = abl_name == "M3_full_multimodal"
        fcols_open = resolve_ablation_features(abl_name, exclude_close_only=True)
        ret5_open = run_return_task_walkforward(
            df, folds_5d, fcols_open, "label_open_excess_ret_5d", use_svd, prep_mat, qa_mat
        )
        out_cols[f"pred_open_ret5_{abl_name}_ridge"] = ret5_open["ridge"]
        out_cols[f"pred_open_ret5_{abl_name}_ens"] = ret5_open["ens"]

    keep_base_cols = [
        *KEY_META_COLUMNS,
        "pre_vix_close",
        "pre_rv_20d",
        "sue_pct",
        "optimism_score",
        "qa_tone_drop",
        "ambiguity_score",
        "qoq_prep_drift",
        *LABEL_COLUMNS,
    ]
    oos_df = pd.concat([df[keep_base_cols], pd.DataFrame(out_cols, index=df.index)], axis=1)
    ev_dt = pd.to_datetime(oos_df["event_trading_date"])
    oos_df["cal_year"] = ev_dt.dt.year
    oos_df["cal_quarter"] = ev_dt.dt.quarter
    oos_df = oos_df[oos_df["cal_year"].isin(MODEL_CFG.oos_test_years)].reset_index(drop=True)

    # Fail-Fast：所有主預測欄位在 OOS 期內不得有 NaN 或 Inf
    pred_cols = list(out_cols.keys())
    assert not oos_df[pred_cols].isna().any().any(), "OOS 預測表存在 NaN！"
    assert np.isfinite(oos_df[pred_cols].to_numpy(dtype=float)).all(), "OOS 預測表存在 Inf！"

    atomic_write_parquet(oos_df, OOS_PREDICTIONS_PATH)
    print(f"[Stage 5A] 嚴格 OOS 預測表已寫入：{OOS_PREDICTIONS_PATH}（{len(oos_df):,} 場 × {oos_df.shape[1]} 欄）")
    return oos_df


if __name__ == "__main__":
    run_stage5_training()
