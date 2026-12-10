"""專案單一事實來源設定模組（Single Source of Truth）。

集中管理所有目錄路徑、資料源識別碼、時間對齊參數、量化回測超參數與 Stage 0 探勘參數，
確保全專案修改任一設定時僅需改動此處。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ==================== 專案根目錄與分層路徑 ====================
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

CONFIG_DIR: Path = PROJECT_ROOT / "config"
PROMPTS_DIR: Path = CONFIG_DIR / "prompts"
UNIVERSE_PATH: Path = CONFIG_DIR / "universe.json"
REDACT_DICT_PATH: Path = CONFIG_DIR / "redact_dict.json"

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "01_raw"
RAW_TRANSCRIPTS_DIR: Path = RAW_DIR / "transcripts_raw"
RAW_MARKET_OHLCV_PATH: Path = RAW_DIR / "market_ohlcv_raw.parquet"
RAW_MACRO_INDEX_PATH: Path = RAW_DIR / "macro_index_raw.parquet"
RAW_EPS_SUE_PATH: Path = RAW_DIR / "eps_sue_raw.parquet"
RAW_NYSE_CALENDAR_PATH: Path = RAW_DIR / "nyse_calendar.parquet"
RAW_RISK_FREE_IRX_PATH: Path = RAW_DIR / "risk_free_irx_raw.parquet"

CLEAN_DIR: Path = DATA_DIR / "02_clean"
CLEAN_TRANSCRIPTS_DIR: Path = CLEAN_DIR / "transcripts_clean"
CACHE_DIR: Path = DATA_DIR / "03_cache"
API_EXTRACT_CACHE_PATH: Path = CACHE_DIR / "api_extract_cache.jsonl"
RETEST_CACHE_PATH: Path = CACHE_DIR / "api_retest_cache.jsonl"
PIPELINE_STATE_DB_PATH: Path = CACHE_DIR / "pipeline_state.sqlite"
BATCH_WORKDIR: Path = CACHE_DIR / "openai_batches"
EMBED_CACHE_DIR: Path = CACHE_DIR / "embed_sections"
EMBED_BATCH_WORKDIR: Path = CACHE_DIR / "openai_embed_batches"

FEATURES_DIR: Path = DATA_DIR / "04_features"
LLM_FEATURES_PATH: Path = FEATURES_DIR / "llm_features.parquet"
EMBED_DRIFT_FEATURES_PATH: Path = FEATURES_DIR / "embed_drift_features.parquet"
SECTION_EMBEDDINGS_PATH: Path = FEATURES_DIR / "section_embeddings.parquet"
MODEL_DATASET_PATH: Path = FEATURES_DIR / "model_dataset.parquet"
OOS_PREDICTIONS_PATH: Path = FEATURES_DIR / "oos_predictions.parquet"
OOS_PREDICTIONS_5D_PATH: Path = FEATURES_DIR / "oos_predictions_5d_exp.parquet"
OOS_PREDICTIONS_20D_SV_PATH: Path = FEATURES_DIR / "oos_predictions_20d_shortvol.parquet"
OOS_PREDICTIONS_PURE_PV_VOL_PATH: Path = FEATURES_DIR / "oos_predictions_pure_pv_vol.parquet"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
STAGE5_FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
SLIDE_FIGURES_DIR: Path = STAGE5_FIGURES_DIR / "slides"
PRESENTATION_PPTX_PATH: Path = PROJECT_ROOT / "FinTech_Group7_Presentation.pptx"
STAGE1_AUDIT_MD: Path = OUTPUTS_DIR / "stage1_raw_audit.md"
STAGE2_AUDIT_MD: Path = OUTPUTS_DIR / "stage2_clean_audit.md"
STAGE3_SMOKE_JSON: Path = OUTPUTS_DIR / "stage3_smoke_5calls_v2.json"
STAGE3_SMOKE_MD: Path = OUTPUTS_DIR / "stage3_smoke_5calls_v2.md"
STAGE3_PILOT_AUDIT_MD: Path = OUTPUTS_DIR / "stage3_pilot_audit.md"
STAGE3_AUDIT_MD: Path = OUTPUTS_DIR / "stage3_llm_audit.md"
STAGE3B_SMOKE_MD: Path = OUTPUTS_DIR / "stage3b_embed_5co_report.md"
STAGE3B_AUDIT_MD: Path = OUTPUTS_DIR / "stage3b_embed_audit.md"
STAGE4_AUDIT_MD: Path = OUTPUTS_DIR / "stage4_feature_audit.md"
STAGE5_METRICS_JSON: Path = OUTPUTS_DIR / "stage5_ablation_metrics.json"
STAGE5_REPORT_MD: Path = OUTPUTS_DIR / "stage5_results_report.md"
STAGE5_5D_METRICS_JSON: Path = OUTPUTS_DIR / "stage5_5d_ablation_metrics.json"
STAGE5_5D_REPORT_MD: Path = OUTPUTS_DIR / "stage5_5d_results_report.md"
STAGE5_5D_EXP_METRICS_JSON: Path = OUTPUTS_DIR / "stage5_5d_exp_metrics.json"
STAGE5_5D_EXP_REPORT_MD: Path = OUTPUTS_DIR / "stage5_5d_exp_report.md"
STAGE5_20D_SV_METRICS_JSON: Path = OUTPUTS_DIR / "stage5_20d_shortvol_metrics.json"
STAGE5_20D_SV_REPORT_MD: Path = OUTPUTS_DIR / "stage5_20d_shortvol_report.md"
STAGE5_EXTREME_VOL_COMPARE_JSON: Path = OUTPUTS_DIR / "stage5_extreme_vol_quant_vs_mm.json"
STAGE5_EXTREME_VOL_COMPARE_MD: Path = OUTPUTS_DIR / "stage5_extreme_vol_quant_vs_mm.md"
FIG_EXTREME_VOL_QUANT_VS_MM: Path = STAGE5_FIGURES_DIR / "fig_extreme_vol_shock_capture_quant_vs_mm.png"
FIG_REP3_VOL_COMPARE_WITH_QUANT: Path = STAGE5_FIGURES_DIR / "fig_rep3_5d_vs_20d_vol_compare_with_quant.png"
STAGE6_METRICS_JSON: Path = OUTPUTS_DIR / "stage6_backtest_metrics.json"
STAGE6_REPORT_MD: Path = OUTPUTS_DIR / "stage6_backtest_report.md"
STAGE6_CHAMPION_LO_TRADES_CSV: Path = OUTPUTS_DIR / "trades_LO_R4_M2_FullRevised.csv"
STAGE6_CHAMPION_LO_DAILY_CSV: Path = OUTPUTS_DIR / "daily_equity_LO_R4_M2_FullRevised.csv"
STAGE6_CHAMPION_BN_TRADES_CSV: Path = OUTPUTS_DIR / "trades_BN_L1_M2_Embed.csv"
STAGE6_CHAMPION_BN_DAILY_CSV: Path = OUTPUTS_DIR / "daily_equity_BN_L1_M2_Embed.csv"
STAGE6_SENSITIVITY_JSON: Path = OUTPUTS_DIR / "stage6_threshold_sensitivity.json"
STAGE6_SENSITIVITY_MD: Path = OUTPUTS_DIR / "stage6_threshold_sensitivity.md"
STAGE6_STAT_SIG_JSON: Path = OUTPUTS_DIR / "stage6_stat_significance.json"
STAGE6_STAT_SIG_MD: Path = OUTPUTS_DIR / "stage6_stat_significance_report.md"

ENV_FILE_CANDIDATES: Tuple[Path, ...] = (
    PROJECT_ROOT / "config.env",
    PROJECT_ROOT / ".env",
)


# ==================== 資料源與樣本範圍設定 ====================
@dataclass(frozen=True)
class DataSettings:
    """資料來源、年份區間與品質門檻設定。"""

    hf_dataset_id: str = "kurry/sp500_earnings_transcripts"
    hf_split: str = "train"
    start_year: int = 2016
    end_year: int = 2026
    market_data_start_date: str = "2015-01-01"
    nyse_calendar_name: str = "NYSE"
    exchange_tz: str = "America/New_York"
    bmo_earliest_hour: int = 6
    market_open_hour: int = 9
    market_open_minute: int = 30
    min_word_count: int = 1500
    dedup_date_window_days: int = 15
    target_universe_min: int = 100
    target_universe_max: int = 150
    min_quarter_completeness: float = 0.90


# ==================== 歷史代碼更名映射（僅限同公司純更名，嚴禁併購標的） ====================
DEFAULT_RENAME_MAP: Dict[str, str] = {
    "FB": "META",
    "ANTM": "ELV",
    "FISV": "FI",
    "COG": "CTRA",
    "WLTW": "WTW",
    "PKI": "RVTY",
    "ABC": "COR",
    "PEAK": "DOC",
    "FLT": "CPAY",
    "RE": "EG",
}


# ==================== Stage 0 探勘參數 ====================
@dataclass(frozen=True)
class ProbeSettings:
    """Stage 0 資料品質前置探勘專用參數。"""

    amc_anchor_tickers: Tuple[str, ...] = ("AAPL", "NVDA", "MSFT", "META", "AMZN")
    bmo_anchor_tickers: Tuple[str, ...] = ("JPM", "BAC", "UNH", "JNJ", "PG")
    qa_marker_patterns: Tuple[str, ...] = (
        r"question[\s\-]+and[\s\-]+answer",
        r"q\s*&\s*a",
        r"first question comes from",
        r"open the (?:floor|line|call) for questions",
        r"we will now begin the question",
        r"our first question",
    )
    sample_years_for_inspection: Tuple[int, ...] = (2016, 2020, 2024)
    schema_sample_limit: int = 200
    probe_report_json: Path = OUTPUTS_DIR / "stage0_probe_report.json"
    probe_report_md: Path = OUTPUTS_DIR / "stage0_probe_summary.md"
    symbol_coverage_csv: Path = OUTPUTS_DIR / "stage0_symbol_coverage.csv"


@dataclass(frozen=True)
class MarketETLSettings:
    """Stage 1 市場量價、大盤、EPS Surprise 與交易日曆擷取設定。"""

    macro_tickers: Tuple[str, ...] = ("^GSPC", "^VIX")
    calendar_start_date: str = "2015-01-01"
    calendar_end_date: str = "2027-12-31"
    yf_batch_size: int = 20
    yf_batch_sleep_sec: float = 0.5
    yf_eps_limit: int = 48
    yf_eps_sleep_sec: float = 0.2
    max_retries: int = 3
    retry_backoff_base_sec: float = 1.5
    min_ohlcv_coverage_ratio: float = 0.95
    parquet_compression: str = "zstd"


@dataclass(frozen=True)
class CleanSettings:
    """Stage 2 文本切分、去識別化與軟刪除品質門檻設定。"""

    header_speaker_labels: Tuple[str, ...] = (
        "executives",
        "analysts",
        "corporate participants",
        "conference call participants",
        "company participants",
        "presentation",
    )
    qa_handoff_patterns: Tuple[str, ...] = (
        r"question[\s\-]+and[\s\-]+answer",
        r"\bq\s*&\s*a\b",
        r"first question comes from",
        r"our first question",
        r"open the (?:floor|line|lines|call) for questions",
        r"open it up (?:for|to) questions",
        r"we will now begin the question",
        r"(?:happy|pleased|ready) to take (?:your )?questions",
        r"ready for (?:your )?questions",
        r"concludes our (?:formal|prepared) (?:remarks|comments)",
        r"\[operator instructions?\]",
        r"we(?:'ll| will) (?:go|move) first to",
        r"limit yourself to one",
        r"turn (?:the call )?(?:back )?over to (?:the )?operator",
    )
    min_prepared_words_before_qa: int = 200
    min_qa_words: int = 150
    audit_sample_size: int = 10


@dataclass(frozen=True)
class LLMSettings:
    """Stage 3A OpenAI 結構化語義抽取與 Batch API 設定。"""

    provider: str = "openai"
    model: str = "gpt-4o-mini"
    prompt_version: str = "v2"
    prompt_path: Path = PROMPTS_DIR / "extract_v2.yaml"
    temperature: float = 0.0
    seed: int = 42
    max_completion_tokens: int = 500
    request_timeout_sec: float = 90.0
    max_retries: int = 3
    retry_backoff_base_sec: float = 2.0
    batch_endpoint: str = "/v1/chat/completions"
    batch_completion_window: str = "24h"
    batch_shard_size: int = 100
    max_batch_file_mb: float = 150.0
    smoke_test_count: int = 5
    pilot_quarters_per_symbol: int = 10
    retest_sample_size: int = 30
    # OpenAI gpt-4o-mini 官方參考定價（USD / 1M tokens）
    sync_input_cost_per_1m: float = 0.15
    sync_output_cost_per_1m: float = 0.60
    batch_input_cost_per_1m: float = 0.075
    batch_output_cost_per_1m: float = 0.30


@dataclass(frozen=True)
class EmbedSettings:
    """Stage 3B 區段級金融語義 Embedding 與跨季偏移設定。"""

    provider: str = "openai"
    model: str = "text-embedding-3-small"
    dimensions: int = 1536
    batch_endpoint: str = "/v1/embeddings"
    batch_completion_window: str = "24h"
    max_chunk_words: int = 3500
    max_chunk_chars: int = 20000
    batch_shard_calls: int = 200
    max_batch_file_mb: float = 150.0
    smoke_symbols: Tuple[str, ...] = ("AAPL", "JPM", "LLY", "XOM", "MCD")
    # OpenAI text-embedding-3-small 官方參考定價（USD / 1M tokens）
    sync_cost_per_1m: float = 0.02
    batch_cost_per_1m: float = 0.01


# ==================== 量化建模與回測參數 ====================
@dataclass(frozen=True)
class QuantSettings:
    """量化特徵、Walk-Forward 切分與交易成本設定。"""

    random_seed: int = 42
    pre_car_windows: Tuple[int, ...] = (20, 60, 120)
    pead_horizons: Tuple[int, ...] = (5, 10, 20)
    purge_gap_trading_days: int = 20
    eps_match_max_days: int = 5
    trading_days_per_year: int = 252
    one_way_cost_bps: float = 10.0
    train_start_year: int = 2016
    initial_train_end_year: int = 2018
    walk_forward_end_year: int = 2024
    post_cutoff_start_year: int = 2025


# ==================== 特徵分組單一事實來源（供 Stage 4 與 Stage 5 消融實驗共用） ====================
KEY_META_COLUMNS: Tuple[str, ...] = (
    "event_id",
    "symbol",
    "gics_sector",
    "year",
    "quarter",
    "session_type",
    "alignment_flag",
    "event_trading_date",
    "pre_end_date",
    "post_5d_date",
    "post_10d_date",
    "post_20d_date",
)

FEATURE_GROUPS: Dict[str, Tuple[str, ...]] = {
    # 嚴格截斷至 Close(t-1) 之事前量價與市場狀態特徵（適用於 Open 與 Close 兩種進場點）
    "market_pre": (
        "pre_ret_5d",
        "pre_ret_20d",
        "pre_ret_60d",
        "pre_ret_120d",
        "pre_car_20d",
        "pre_car_60d",
        "pre_car_120d",
        "pre_rv_20d",
        "pre_rv_60d",
        "pre_rv_ratio_20_60",
        "pre_amihud_20d",
        "pre_vol_ratio_5_20",
        "pre_drawdown_60d",
        "pre_beta_60d",
        "pre_spx_ret_20d",
        "pre_spx_ret_60d",
        "pre_spx_rv_20d",
        "pre_vix_close",
        "pre_vix_chg_5d",
        "pre_vix_chg_20d",
        "pre_vix_pct_rank_252d",
    ),
    # 事件日硬財報、文本結構與事件日可觀測價量反應（Close(t=0) 進場基準）
    "hard_event": (
        "sue_pct",
        "sue_diff",
        "sue_beat_flag",
        "sue_available",
        "is_bmo",
        "prepared_word_count",
        "qa_word_count",
        "total_word_count",
        "qa_word_ratio",
        "log_total_words",
        "qoq_word_count_pct_chg",
    ),
    # 僅在 Close(t=0) 進場點可觀測之事件日反應特徵（Open(t=0) 敏感度測試時自動排除）
    "event_day_close_only": (
        "event_day_ret",
        "event_day_excess_ret",
        "overnight_gap",
        "intraday_reversal",
        "event_day_vol_ratio",
    ),
    # Stage 3A LLM 結構化情緒與跨季差分特徵
    "llm_sentiment": (
        "prepared_optimism",
        "qa_optimism",
        "optimism_score",
        "qa_tone_drop",
        "ambiguity_score",
        "qa_evasiveness",
        "guidance_revision",
        "qoq_prep_opt_diff",
        "qoq_qa_opt_diff",
        "qoq_opt_diff",
        "qoq_tone_drop_diff",
        "qoq_amb_diff",
        "qoq_evas_diff",
        "qoq_guid_diff",
        "opt_vs_trailing_4q_mean",
    ),
    # Stage 3B 區段級 Embedding 跨季語義偏移與背離特徵
    "embed_drift": (
        "prep_qa_divergence",
        "qoq_prep_drift",
        "qoq_qa_drift",
        "qoq_full_drift",
        "yoy_prep_drift",
        "yoy_qa_drift",
        "prep_drift_vs_4q_centroid",
        "qa_drift_vs_4q_centroid",
    ),
    # 多模態領域交互項（情緒／語義 × 市場波動／硬財報）
    "interactions": (
        "opt_x_vix",
        "amb_x_rv20",
        "drift_x_rv20",
        "opt_x_sue_sign",
        "tone_drop_x_evas",
    ),
    # 5 日短週期專屬事前量價特徵（嚴格 <= Close(t-1)，Open/Close 皆可用）
    "short_quant_pre": (
        "pre_rv_5d",
        "pre_rv_ratio_5_20",
        "pre_car_5d",
        "pre_hl_range_5d",
        "pre_vix_rv_spread",
    ),
    # 5 日短週期專屬事件日微結構特徵（僅 Close(t=0) 進場可用）
    "short_quant_event": (
        "event_day_hl_range",
        "event_day_abs_gap",
    ),
    # 5 日短週期事前多模態交互項（Open/Close 皆可用）
    "short_mm_pre": (
        "amb_x_rv5",
        "drift_x_rv5",
    ),
    # 5 日短週期事件日多模態背離交互項（僅 Close(t=0) 進場可用）
    "short_mm_event": (
        "gap_x_tone_drop",
        "gap_x_opt_chg",
        "reversal_x_evas",
        "event_range_x_amb",
    ),
}

CLOSE_ONLY_FEATURE_GROUPS: Tuple[str, ...] = (
    "event_day_close_only",
    "short_quant_event",
    "short_mm_event",
)

LABEL_COLUMNS: Tuple[str, ...] = (
    "label_ret_5d",
    "label_spx_ret_5d",
    "label_excess_ret_5d",
    "label_ret_10d",
    "label_spx_ret_10d",
    "label_excess_ret_10d",
    "label_ret_20d",
    "label_spx_ret_20d",
    "label_excess_ret_20d",
    "label_open_excess_ret_5d",
    "label_open_excess_ret_10d",
    "label_open_excess_ret_20d",
    "label_rv_5d",
    "label_rv_10d",
    "label_rv_20d",
    "label_log_rv_5d",
    "label_log_rv_10d",
    "label_log_rv_20d",
    "label_rv_ratio_5d",
    "label_rv_ratio_20d",
)


# ==================== Stage 5 Walk-Forward 建模、消融與回測參數 ====================
ABLATION_SETS: Dict[str, Tuple[str, ...]] = {
    "M0_quant_base": ("market_pre", "hard_event", "event_day_close_only"),
    "M1_plus_llm": ("market_pre", "hard_event", "event_day_close_only", "llm_sentiment"),
    "M2_plus_embed": ("market_pre", "hard_event", "event_day_close_only", "llm_sentiment", "embed_drift"),
    "M3_full_multimodal": (
        "market_pre",
        "hard_event",
        "event_day_close_only",
        "llm_sentiment",
        "embed_drift",
        "interactions",
    ),
}


@dataclass(frozen=True)
class ModelSettings:
    """Stage 5 淺樹正則化模型超參數、SVD 維度與回測設定。"""

    random_seed: int = 42
    oos_test_years: Tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024, 2025)
    embed_svd_components_per_section: int = 4
    winsor_lower_q: float = 0.01
    winsor_upper_q: float = 0.99
    ridge_ret_alpha: float = 150.0
    ridge_vol_alpha: float = 15.0
    lgb_ret_params: Dict[str, object] = field(
        default_factory=lambda: {
            "objective": "huber",
            "n_estimators": 180,
            "learning_rate": 0.03,
            "max_depth": 3,
            "num_leaves": 7,
            "min_child_samples": 40,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "random_state": 42,
            "n_jobs": 4,
            "verbose": -1,
        }
    )
    xgb_ret_params: Dict[str, object] = field(
        default_factory=lambda: {
            "objective": "reg:pseudohubererror",
            "n_estimators": 180,
            "learning_rate": 0.03,
            "max_depth": 3,
            "min_child_weight": 30,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "random_state": 42,
            "n_jobs": 4,
            "verbosity": 0,
        }
    )
    lgb_vol_params: Dict[str, object] = field(
        default_factory=lambda: {
            "objective": "regression",
            "n_estimators": 220,
            "learning_rate": 0.03,
            "max_depth": 4,
            "num_leaves": 12,
            "min_child_samples": 30,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.5,
            "reg_lambda": 3.0,
            "random_state": 42,
            "n_jobs": 4,
            "verbose": -1,
        }
    )
    quintile_pct: float = 0.20
    causal_rank_lookback_events: int = 240
    min_active_slots_denom: int = 10
    cost_bps_grid: Tuple[float, ...] = (0.0, 10.0, 20.0)
    vol_overlay_quantile: float = 0.80
    vol_overlay_scale: float = 0.50


ABLATION_SETS_5D: Dict[str, Tuple[str, ...]] = {
    "S0_quant_5d": (
        "market_pre",
        "hard_event",
        "event_day_close_only",
        "short_quant_pre",
        "short_quant_event",
    ),
    "S1_plus_llm_5d": (
        "market_pre",
        "hard_event",
        "event_day_close_only",
        "short_quant_pre",
        "short_quant_event",
        "llm_sentiment",
    ),
    "S1b_llm_short_mm_5d": (
        "market_pre",
        "hard_event",
        "event_day_close_only",
        "short_quant_pre",
        "short_quant_event",
        "llm_sentiment",
        "short_mm_pre",
        "short_mm_event",
    ),
    "S2_plus_embed_5d": (
        "market_pre",
        "hard_event",
        "event_day_close_only",
        "short_quant_pre",
        "short_quant_event",
        "llm_sentiment",
        "embed_drift",
    ),
    "S3_full_5d": (
        "market_pre",
        "hard_event",
        "event_day_close_only",
        "short_quant_pre",
        "short_quant_event",
        "llm_sentiment",
        "embed_drift",
        "interactions",
        "short_mm_pre",
        "short_mm_event",
    ),
}

ABLATION_SETS_20D_SV: Dict[str, Tuple[str, ...]] = {
    "V0_quant_20d_sv": (
        "market_pre",
        "hard_event",
        "event_day_close_only",
        "short_quant_pre",
        "short_quant_event",
    ),
    "V1_plus_llm_20d_sv": (
        "market_pre",
        "hard_event",
        "event_day_close_only",
        "short_quant_pre",
        "short_quant_event",
        "llm_sentiment",
    ),
    "V2_plus_embed_20d_sv": (
        "market_pre",
        "hard_event",
        "event_day_close_only",
        "short_quant_pre",
        "short_quant_event",
        "llm_sentiment",
        "embed_drift",
    ),
    "V3_full_20d_sv": (
        "market_pre",
        "hard_event",
        "event_day_close_only",
        "short_quant_pre",
        "short_quant_event",
        "llm_sentiment",
        "embed_drift",
        "interactions",
        "short_mm_pre",
        "short_mm_event",
    ),
}


# 嚴格純價量基準（排除硬財報 SUE、法說會字數與所有語義特徵，僅保留市場 OHLCV / VIX / SPX 價量微結構）
ABLATION_SETS_PURE_PV: Dict[str, Tuple[str, ...]] = {
    "P0_pure_pv_base": ("market_pre", "event_day_close_only"),
    "P0_pure_pv_sv": (
        "market_pre",
        "event_day_close_only",
        "short_quant_pre",
        "short_quant_event",
    ),
}

EXTREME_VOL_SHOCK_THRESHOLD: float = 0.60
EXTREME_VOL_SENSITIVITY_THRESHOLD: float = 0.50


@dataclass(frozen=True)
class Model5DSettings:
    """5 日短週期專屬建模參數（僅於各折訓練視窗內時序交叉驗證選優，零測試集調參）。"""

    random_seed: int = 42
    inner_ts_splits: int = 4
    embed_svd_components_per_section: int = 4
    ridge_ret_alpha_grid: Tuple[float, ...] = (50.0, 150.0, 500.0, 1500.0, 5000.0)
    ridge_vol_alpha_grid: Tuple[float, ...] = (5.0, 15.0, 50.0, 150.0, 500.0)
    enet_ret_alphas: Tuple[float, ...] = (0.0005, 0.001, 0.003, 0.008, 0.02)
    enet_vol_alphas: Tuple[float, ...] = (0.002, 0.005, 0.015, 0.04, 0.10)
    enet_l1_ratios: Tuple[float, ...] = (0.15, 0.50, 0.85)
    huber_alpha_grid: Tuple[float, ...] = (10.0, 50.0, 200.0, 1000.0)
    lgb_ret_5d_params: Dict[str, object] = field(
        default_factory=lambda: {
            "objective": "huber",
            "n_estimators": 140,
            "learning_rate": 0.025,
            "max_depth": 2,
            "num_leaves": 4,
            "min_child_samples": 60,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.60,
            "reg_alpha": 2.0,
            "reg_lambda": 10.0,
            "random_state": 42,
            "n_jobs": 4,
            "verbose": -1,
        }
    )
    xgb_ret_5d_params: Dict[str, object] = field(
        default_factory=lambda: {
            "objective": "reg:pseudohubererror",
            "n_estimators": 140,
            "learning_rate": 0.025,
            "max_depth": 2,
            "min_child_weight": 50,
            "subsample": 0.75,
            "colsample_bytree": 0.60,
            "reg_alpha": 2.0,
            "reg_lambda": 10.0,
            "random_state": 42,
            "n_jobs": 4,
            "verbosity": 0,
        }
    )
    lgb_vol_5d_params: Dict[str, object] = field(
        default_factory=lambda: {
            "objective": "regression",
            "n_estimators": 180,
            "learning_rate": 0.025,
            "max_depth": 3,
            "num_leaves": 8,
            "min_child_samples": 40,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "random_state": 42,
            "n_jobs": 4,
            "verbose": -1,
        }
    )
    xgb_vol_5d_params: Dict[str, object] = field(
        default_factory=lambda: {
            "objective": "reg:squarederror",
            "n_estimators": 180,
            "learning_rate": 0.025,
            "max_depth": 3,
            "min_child_weight": 35,
            "subsample": 0.80,
            "colsample_bytree": 0.75,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "random_state": 42,
            "n_jobs": 4,
            "verbosity": 0,
        }
    )


DATA_CFG = DataSettings()
MARKET_ETL_CFG = MarketETLSettings()
CLEAN_CFG = CleanSettings()
LLM_CFG = LLMSettings()
EMBED_CFG = EmbedSettings()
PROBE_CFG = ProbeSettings()
QUANT_CFG = QuantSettings()
MODEL_CFG = ModelSettings()
MODEL_5D_CFG = Model5DSettings()


@dataclass(frozen=True)
class StrategySettings:
    """Stage 6 三引擎多尺度 Portable Alpha 與主動多頭策略參數（嚴格因果，零前視）。"""

    hold_days: int = 20
    top_pct: float = 0.20  # Top 20% 高信念右側進場門檻（嚴格因果歷史分位）
    causal_lookback_events: int = 240  # 歷史滾動參考場次（約兩季）
    causal_min_history: int = 30
    shock_5d_veto_quantile: float = 0.85  # 5d 波動率首週爆表避雷紅燈門檻（P85）
    sem_opt_low_quantile: float = 0.15  # LLM 樂觀度極低紅燈（後 15%）
    sem_amb_high_quantile: float = 0.85  # LLM 模糊度極高紅燈（前 15%）
    min_slots_denom: int = 10  # 避免空窗期單押過重之最低部位分母
    max_single_weight: float = 0.10  # 單檔部位上限 10%
    inv_vol_clip_min: float = 0.50  # 反波動率倍數下限（防止極端低波動過重押注）
    inv_vol_clip_max: float = 1.75  # 反波動率倍數上限
    stock_cost_bps_one_way: float = 10.0  # 個股單邊交易成本（手續費+滑價）
    spy_hedge_cost_bps_one_way: float = 2.0  # SPY ETF 對沖端單邊摩擦成本
    beta_clip_min: float = 0.50
    beta_clip_max: float = 1.50
    target_vol_portable_alpha: float = 0.06  # Portable Alpha 組合目標年化波動 6%
    target_vol_long_only: float = 0.12  # Long-Only 組合目標年化波動 12%
    vol_target_lookback_days: int = 20  # 組合已實現波動估計回看天數（嚴格 <= t-1）
    vol_target_min_scale: float = 0.35  # 恐慌期最低總曝險下限
    # 修正版（保留高波動 PEAD Alpha，採溫和縮倉而非一刀切踢除）集中參數
    soft_shock_5d_scale: float = 0.50  # 5d 預測波動 >= P85 時縮減至半倉（保留 Alpha 同時腰斬首週衝擊）
    soft_vol_20d_quantile: float = 0.85  # 20d 預測波動溫和降權門檻（P85）
    soft_vol_20d_scale: float = 0.70  # 20d 預測波動 >= P85 時溫和降權至 0.70x（雙重觸發則為 0.35x）
    # 混淆矩陣與門檻穩健性檢查（僅供診斷驗證非參數孤島，絕不於 OOS 調參替換主設定）
    cm_risk_quantiles: Tuple[float, ...] = (0.80, 0.85)
    cm_high_alert_quantile: float = 0.65  # 高警戒操作點（ROC 膝部，平衡 Recall 與 Specificity）
    cm_severity_rv_cutoffs: Tuple[float, ...] = (0.40, 0.50, 0.60)  # 極端風險分級檢驗絕對波動門檻
    sensitivity_risk_quantiles: Tuple[float, ...] = (0.80, 0.85, 0.90)


STRAT_CFG = StrategySettings()


@dataclass(frozen=True)
class StatSigSettings:
    """Stage 6 統計顯著性與公平基準對照實驗事前鎖定參數（Pre-Registered, Zero P-Hacking）。"""

    random_seed: int = 42
    newey_west_lags: int = 20  # 對應 20 交易日重疊持有視窗
    quarterly_nw_lags: int = 2  # 對應 26 季橫斷面 RankIC 序列相關修正
    bootstrap_iters: int = 5000  # Circular / Stationary Block Bootstrap 重抽樣次數
    bootstrap_block_len: int = 20  # 區塊長度 = 20 交易日
    dsr_n_trials: int = 22  # Stage 6 實際回測策略組數（誠實多重檢定校正）
    dsr_sensitivity_trials: Tuple[int, ...] = (10, 22, 40)
    alpha_levels: Tuple[float, ...] = (0.10, 0.05, 0.01)
    irx_ticker: str = "^IRX"  # 13 週美國國庫券年化殖利率（%）
    irx_start_date: str = "2018-01-01"
    irx_end_date: str = "2026-01-01"
    spy_vt_cost_bps_one_way: float = 2.0  # SPY 目標波動基準每日調倉單邊成本
    power_alpha: float = 0.05
    power_target: float = 0.80


STAT_CFG = StatSigSettings()


def ensure_project_dirs() -> None:
    """建立專案標準資料夾結構（冪等操作，不覆寫既有資料）。"""
    for directory in (
        CONFIG_DIR,
        PROMPTS_DIR,
        RAW_DIR,
        CLEAN_DIR,
        CACHE_DIR,
        BATCH_WORKDIR,
        EMBED_CACHE_DIR,
        EMBED_BATCH_WORKDIR,
        FEATURES_DIR,
        OUTPUTS_DIR,
        STAGE5_FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def load_project_env(
    candidates: Tuple[Path, ...] = ENV_FILE_CANDIDATES,
    override: bool = False,
) -> Optional[Path]:
    """依序載入專案環境變數檔（預設優先 config.env，其次 .env），回傳實際載入之路徑。"""
    from dotenv import load_dotenv

    for env_path in candidates:
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=override)
            return env_path
    return None


def load_universe(path: Path = UNIVERSE_PATH) -> Dict[str, object]:
    """讀取股票池設定檔，若檔案不存在則拋出明確錯誤。"""
    if not path.exists():
        raise FileNotFoundError(
            f"找不到股票池設定檔：{path}。請先完成 Stage 0 探勘並產生 config/universe.json。"
        )
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "symbols" not in data or not isinstance(data["symbols"], list):
        raise ValueError(f"股票池設定檔格式錯誤，缺少 symbols 清單：{path}")
    return data
