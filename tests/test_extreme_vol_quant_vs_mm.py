"""嚴格純價量 vs. 量化基準 vs. 多模態極端波動劇震捕捉實驗單元與端到端驗證測試。"""

from __future__ import annotations

import importlib
import json

import numpy as np
import pyarrow.parquet as pq

from src.config import (
    FEATURE_GROUPS,
    FIG_EXTREME_VOL_QUANT_VS_MM,
    FIG_REP3_VOL_COMPARE_WITH_QUANT,
    OOS_PREDICTIONS_20D_SV_PATH,
    OOS_PREDICTIONS_5D_PATH,
    OOS_PREDICTIONS_PATH,
    OOS_PREDICTIONS_PURE_PV_VOL_PATH,
    STAGE5_EXTREME_VOL_COMPARE_JSON,
    STAGE5_EXTREME_VOL_COMPARE_MD,
)

mod = importlib.import_module("src.18_eval_extreme_vol_quant_vs_mm")


def test_pure_pv_features_strictly_exclude_non_price_volume() -> None:
    """驗證 P0 純價量特徵嚴格排除硬財報 SUE、法說會字數、LLM、Embedding、交互項與標籤欄位。"""
    forbidden_groups = (
        "hard_event",
        "llm_sentiment",
        "embed_drift",
        "interactions",
        "short_mm_pre",
        "short_mm_event",
    )
    forbidden_cols = {c for g in forbidden_groups for c in FEATURE_GROUPS[g]}

    base_cols = mod.resolve_pure_pv_features("P0_pure_pv_base")
    sv_cols = mod.resolve_pure_pv_features("P0_pure_pv_sv")

    assert len(base_cols) == len(FEATURE_GROUPS["market_pre"]) + len(FEATURE_GROUPS["event_day_close_only"])
    assert len(sv_cols) > len(base_cols)
    assert set(base_cols).isdisjoint(forbidden_cols)
    assert set(sv_cols).isdisjoint(forbidden_cols)
    assert all(not c.startswith("label_") for c in sv_cols)


def test_pure_pv_oos_predictions_aligned_and_finite() -> None:
    """驗證純價量 OOS 預測表與原 20d/5d/20d+SV OOS 表主鍵完全對齊且無 NaN/Inf。"""
    oos_pv = pq.read_table(OOS_PREDICTIONS_PURE_PV_VOL_PATH).to_pandas()
    oos_orig = pq.read_table(OOS_PREDICTIONS_PATH).to_pandas()
    oos_5d = pq.read_table(OOS_PREDICTIONS_5D_PATH).to_pandas()
    oos_20d_sv = pq.read_table(OOS_PREDICTIONS_20D_SV_PATH).to_pandas()

    assert len(oos_pv) == len(oos_orig) == len(oos_5d) == len(oos_20d_sv) == 3054
    assert (oos_pv["event_id"].values == oos_orig["event_id"].values).all()
    assert (oos_pv["event_id"].values == oos_5d["event_id"].values).all()
    assert (oos_pv["event_id"].values == oos_20d_sv["event_id"].values).all()

    pred_cols = [c for c in oos_pv.columns if c.startswith("pv")]
    assert len(pred_cols) == 10
    vals = oos_pv[pred_cols].to_numpy(dtype=float)
    assert np.isfinite(vals).all()
    assert (vals > 0.0).all()


def test_extreme_vol_outputs_and_figures_valid() -> None:
    """驗證對照 JSON、Markdown 報告與兩張高解析度圖表皆完整產出且數值落在合理區間。"""
    assert STAGE5_EXTREME_VOL_COMPARE_JSON.exists()
    assert STAGE5_EXTREME_VOL_COMPARE_MD.exists()
    assert FIG_EXTREME_VOL_QUANT_VS_MM.exists() and FIG_EXTREME_VOL_QUANT_VS_MM.stat().st_size > 20_000
    assert FIG_REP3_VOL_COMPARE_WITH_QUANT.exists() and FIG_REP3_VOL_COMPARE_WITH_QUANT.stat().st_size > 20_000

    data = json.loads(STAGE5_EXTREME_VOL_COMPARE_JSON.read_text(encoding="utf-8"))
    assert data["oos_n_events"] == 3054
    for horizon_key, expected_n in (("horizon_5d", 108), ("horizon_20d", 98)):
        block = data[horizon_key]
        for entry in block.values():
            assert entry["n_extreme_60"] == expected_n
            assert 0.0 <= entry["capture_60_pct"] <= 100.0
            assert 0.0 <= entry["hits_60"] <= expected_n
            assert 0.5 <= entry["roc_auc"] <= 1.0
            assert entry["qlike"] > 0.0
