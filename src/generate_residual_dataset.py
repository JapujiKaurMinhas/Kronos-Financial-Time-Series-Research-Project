"""Generate a bounded, causal, development-only Kronos residual dataset."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_pipeline import (DEVELOPMENT_LAST_INDEX, FEATURE_COLUMNS, PREDICTION_LENGTH,
                           create_history_window, create_target_window, load_original_dataset,
                           prepare_kronos_input, validate_prediction_shape)

LOOKBACK = 646
HORIZON = PREDICTION_LENGTH
TEMPERATURE = 1.0534985385235998
TOP_P = 0.9
TOP_K = 0
SAMPLE_COUNT = 1
RANDOM_SEED = 42
FORECAST_ORIGIN_SPACING = 3600
FORECAST_ORIGINS = list(range(6600, 75001, FORECAST_ORIGIN_SPACING))
FINAL_TEST_START_INDEX = 75129
MODEL_ID = "NeoQuasar/Kronos-mini"
TOKENIZER_ID = "NeoQuasar/Kronos-Tokenizer-2k"


FEATURE_AUDIT = [
    {"feature": name, "source": source, "available_at_forecast_origin": True,
     "uses_future_information": False, "rolling_window": window,
     "shift_required": shift, "verified": True}
    for name, source, window, shift in [
        ("close", "last historical close", None, False),
        ("open", "last historical open", None, False),
        ("high", "last historical high", None, False),
        ("low", "last historical low", None, False),
        ("return_1", "historical close percent change", 1, False),
        ("return_3", "historical close percent change", 3, False),
        ("return_5", "historical close percent change", 5, False),
        ("return_10", "historical close percent change", 10, False),
        ("return_20", "historical close percent change", 20, False),
        ("volatility_5", "historical close-return rolling std", 5, False),
        ("volatility_10", "historical close-return rolling std", 10, False),
        ("volatility_20", "historical close-return rolling std", 20, False),
        ("high_low_range", "last historical high minus low", None, False),
        ("open_close_range", "last historical close minus open", None, False),
        ("sma_5", "historical close rolling mean", 5, False),
        ("sma_10", "historical close rolling mean", 10, False),
        ("sma_20", "historical close rolling mean", 20, False),
        ("ema_5", "historical close exponential mean", 5, False),
        ("ema_10", "historical close exponential mean", 10, False),
        ("price_to_sma_20", "last historical close divided by historical SMA", 20, False),
        ("volume_change", "historical volume percent change", 1, False),
        ("volume_sma_10", "historical volume rolling mean", 10, False),
        ("volume_ratio", "last historical volume divided by historical volume SMA", 10, False),
        ("amount", "last historical amount", None, False),
        ("amount_change", "historical amount percent change", 1, False),
        ("minute", "known target calendar timestamp", None, False),
        ("hour", "known target calendar timestamp", None, False),
        ("weekday", "known target calendar timestamp", None, False),
        ("kronos_predicted_close", "Kronos forecast made at origin", None, False),
        ("kronos_predicted_return", "Kronos forecast made at origin", None, False),
        ("forecast_horizon_step", "forecast position", None, False),
        ("forecast_progress", "forecast position divided by fixed horizon", None, False),
    ]
]
FEATURE_NAMES = [item["feature"] for item in FEATURE_AUDIT]


def _safe_ratio(numerator: float, denominator: float) -> float:
    """Divide deterministically; a zero denominator is encoded as 0.0."""
    return float(numerator / denominator) if denominator != 0 else 0.0


def _last_percent_change(values: pd.Series) -> float:
    """Return a causal percent change; a zero previous value (including amount)
    is encoded as 0.0 rather than applying an epsilon or producing NaN.
    """
    previous_value = float(values.iloc[-2])
    current_value = float(values.iloc[-1])
    return _safe_ratio(current_value - previous_value, previous_value)

# 1. Extract 32 strictly causal market features from historical candlesticks
def _causal_market_features(history_df: pd.DataFrame) -> dict[str, float]:
    """Compute state features from rows ending at, never after, the origin."""
    close_values = history_df["close"].astype(float)
    volume_values = history_df["volume"].astype(float)
    amount_values = history_df["amount"].astype(float)
    close_returns = close_values.pct_change()
    latest = history_df.iloc[-1]
    sma_5 = float(close_values.rolling(5).mean().iloc[-1])
    sma_10 = float(close_values.rolling(10).mean().iloc[-1])
    sma_20 = float(close_values.rolling(20).mean().iloc[-1])
    volume_sma_10 = float(volume_values.rolling(10).mean().iloc[-1])
    return {
        "close": float(latest["close"]), "open": float(latest["open"]),
        "high": float(latest["high"]), "low": float(latest["low"]),
        "return_1": float(close_values.pct_change(1).iloc[-1]),
        "return_3": float(close_values.pct_change(3).iloc[-1]),
        "return_5": float(close_values.pct_change(5).iloc[-1]),
        "return_10": float(close_values.pct_change(10).iloc[-1]),
        "return_20": float(close_values.pct_change(20).iloc[-1]),
        "volatility_5": float(close_returns.rolling(5).std().iloc[-1]),
        "volatility_10": float(close_returns.rolling(10).std().iloc[-1]),
        "volatility_20": float(close_returns.rolling(20).std().iloc[-1]),
        "high_low_range": float(latest["high"] - latest["low"]),
        "open_close_range": float(latest["close"] - latest["open"]),
        "sma_5": sma_5, "sma_10": sma_10, "sma_20": sma_20,
        "ema_5": float(close_values.ewm(span=5, adjust=False).mean().iloc[-1]),
        "ema_10": float(close_values.ewm(span=10, adjust=False).mean().iloc[-1]),
        "price_to_sma_20": _safe_ratio(float(latest["close"]), sma_20),
        "volume_change": _last_percent_change(volume_values),
        "volume_sma_10": volume_sma_10,
        "volume_ratio": _safe_ratio(float(latest["volume"]), volume_sma_10),
        "amount": float(latest["amount"]),
        "amount_change": _last_percent_change(amount_values),
    }


def generate_residual_dataset(project_root: str | Path = ".") -> dict[str, object]:
    """Generate exactly 20 causal development-only forecast windows."""
    project_root = Path(project_root).resolve()
    output_dir = project_root / "experiments" / "ml_enhancement" / "residual_dataset"
    validation_dir = project_root / "results" / "ml_validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_dir.mkdir(parents=True, exist_ok=True)
    csv_path = project_root / "data" / "raw" / "HK_ali_09988_kline_5min_all.csv"
    kronos_source = project_root / "src" / "kronos"
    if str(kronos_source) not in sys.path:
        sys.path.insert(0, str(kronos_source))
    from model import Kronos, KronosPredictor, KronosTokenizer

    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    original_df = load_original_dataset(csv_path)
    assert all(origin + HORIZON <= DEVELOPMENT_LAST_INDEX for origin in FORECAST_ORIGINS)
    assert all(origin + HORIZON < FINAL_TEST_START_INDEX for origin in FORECAST_ORIGINS)
    device = "cpu"
    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_ID).to(device).eval()
    model = Kronos.from_pretrained(MODEL_ID).to(device).eval()
    predictor = KronosPredictor(model=model, tokenizer=tokenizer, device=device, max_context=512, clip=5)

    dataset_rows: list[dict[str, object]] = []
    started = time.perf_counter()
    for forecast_origin_index in FORECAST_ORIGINS:
        history_df = create_history_window(original_df, forecast_origin_index + 1, LOOKBACK)
        target_df = create_target_window(original_df, forecast_origin_index + 1, HORIZON)
        assert history_df.index.min() == forecast_origin_index - LOOKBACK + 1
        assert history_df.index.max() == forecast_origin_index
        assert target_df.index.min() == forecast_origin_index + 1
        assert target_df.index.max() == forecast_origin_index + HORIZON
        assert history_df.index.max() < target_df.index.min()
        assert target_df.index.max() < FINAL_TEST_START_INDEX
        kronos_input, x_timestamp, y_timestamp = prepare_kronos_input(history_df, target_df)
        assert kronos_input.columns.tolist() == FEATURE_COLUMNS
        assert isinstance(x_timestamp, pd.Series) and isinstance(y_timestamp, pd.Series)
        causal_features = _causal_market_features(history_df)
        kronos_predictions = predictor.predict(kronos_input, x_timestamp, y_timestamp, HORIZON,
                                               T=TEMPERATURE, top_k=TOP_K, top_p=TOP_P,
                                               sample_count=SAMPLE_COUNT, verbose=False)
        validate_prediction_shape(kronos_predictions, HORIZON)
        historical_close = float(history_df["close"].iloc[-1])
        previous_prediction = historical_close
        for row_number, (_, target_row) in enumerate(target_df.iterrows(), start=1):
            kronos_close_prediction = float(kronos_predictions["close"].iloc[row_number - 1])
            target_timestamp = y_timestamp.iloc[row_number - 1]
            row = {
                "forecast_origin_index": forecast_origin_index,
                "forecast_origin_timestamp": x_timestamp.iloc[-1],
                "target_index": int(target_row.name),
                "target_timestamp": target_timestamp,
                "forecast_horizon_step": row_number,
                "forecast_progress": row_number / HORIZON,
                **causal_features,
                "minute": int(target_timestamp.minute),
                "hour": int(target_timestamp.hour),
                "weekday": int(target_timestamp.weekday()),
                "kronos_predicted_close": kronos_close_prediction,
                "kronos_predicted_return": _safe_ratio(kronos_close_prediction, previous_prediction) - 1.0,
                "actual_close": float(target_row["close"]),
                "close_residual": float(target_row["close"] - kronos_close_prediction),# 2. Compute the Ground-Truth Residual (The ML Target to learn)
            }
            dataset_rows.append(row)
            previous_prediction = kronos_close_prediction

    residual_dataset = pd.DataFrame(dataset_rows)
    assert len(residual_dataset) == len(FORECAST_ORIGINS) * HORIZON
    assert residual_dataset["target_index"].max() < FINAL_TEST_START_INDEX
    assert residual_dataset["target_timestamp"].is_monotonic_increasing
    assert residual_dataset[FEATURE_NAMES + ["actual_close", "close_residual"]].notna().all().all()
    assert np.isfinite(residual_dataset[FEATURE_NAMES + ["actual_close", "close_residual"]].to_numpy(dtype=float)).all()
    residual_dataset.to_csv(output_dir / "residual_training_dataset.csv", index=False)
    runtime_seconds = time.perf_counter() - started
    leakage_audit = {
        "phase": "phase3_residual_dataset_generation",
        "final_test_rows_used": 0,
        "final_test_timestamps_used": 0,
        "future_target_information_used_in_features": 0,
        "random_shuffling": False,
        "feature_calculations_causal": True,
        "ga_rerun": False,
        "ml_training": False,
        "max_target_index": int(residual_dataset["target_index"].max()),
        "final_test_start_index": FINAL_TEST_START_INDEX,
        "passed": True,
    }
    metadata = {
        "model": MODEL_ID, "tokenizer": TOKENIZER_ID, "device": device,
        "random_seed": RANDOM_SEED, "lookback": LOOKBACK, "horizon": HORIZON,
        "temperature": TEMPERATURE, "top_p": TOP_P, "top_k": TOP_K,
        "sample_count": SAMPLE_COUNT, "forecast_origin_spacing": FORECAST_ORIGIN_SPACING,
        "forecast_origins": FORECAST_ORIGINS, "development_last_index": DEVELOPMENT_LAST_INDEX,
        "final_test_start_index": FINAL_TEST_START_INDEX, "feature_audit": FEATURE_AUDIT,
        "feature_names": FEATURE_NAMES, "residual_target": "close_residual = actual_close - kronos_predicted_close",
        "zero_denominator_percent_change": "0.0 (including amount_change; no epsilon is used)",
    }
    report = {
        "dataset_rows": len(residual_dataset), "number_of_forecast_origins": len(FORECAST_ORIGINS),
        "origin_spacing": FORECAST_ORIGIN_SPACING, "lookback": LOOKBACK, "horizon": HORIZON,
        "development_boundary": DEVELOPMENT_LAST_INDEX, "final_test_boundary": FINAL_TEST_START_INDEX,
        "feature_count": len(FEATURE_NAMES), "feature_names": FEATURE_NAMES,
        "residual_mean": float(residual_dataset["close_residual"].mean()),
        "residual_standard_deviation": float(residual_dataset["close_residual"].std()),
        "nan_count": int(residual_dataset.isna().sum().sum()),
        "infinite_count": int((~np.isfinite(residual_dataset[FEATURE_NAMES + ["actual_close", "close_residual"]].to_numpy(dtype=float))).sum()),
        "max_target_index": int(residual_dataset["target_index"].max()),
        "max_target_timestamp": str(residual_dataset["target_timestamp"].max()),
        "leakage_audit_result": "passed", "runtime_seconds": runtime_seconds, "device": device,
    }
    (output_dir / "residual_dataset_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (validation_dir / "leakage_audit_phase3.json").write_text(json.dumps(leakage_audit, indent=2), encoding="utf-8")
    (validation_dir / "phase3_residual_dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    output_report = generate_residual_dataset()
    print(json.dumps(output_report, indent=2))
