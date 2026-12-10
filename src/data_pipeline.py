"""Safe, reusable data preparation for the Kronos development pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

TIMESTAMP_COL: Final = "timestamps"
FEATURE_COLUMNS: Final = ["open", "high", "low", "close", "volume", "amount"]
# Source-file schema is preserved independently from Kronos's required internal
# feature ordering (FEATURE_COLUMNS).
EXPECTED_COLUMNS: Final = [TIMESTAMP_COL, "open", "close", "high", "low", "volume", "amount"]
EXPECTED_ROWS: Final = 93_912
DEVELOPMENT_LAST_INDEX: Final = 75_128
FINAL_TEST_FIRST_INDEX: Final = 75_129
PREDICTION_LENGTH: Final = 120


def validate_dataset(original_df: pd.DataFrame) -> pd.DataFrame:
    """Validate the immutable source dataset and return it for composition."""
    assert len(original_df) == EXPECTED_ROWS, f"Expected {EXPECTED_ROWS} rows; found {len(original_df)}"
    assert original_df.columns.tolist() == EXPECTED_COLUMNS, "Dataset schema differs from the approved schema"
    assert "timestamp" not in original_df.columns, "Ambiguous timestamp column must not exist"
    assert pd.api.types.is_datetime64_any_dtype(original_df[TIMESTAMP_COL]), "timestamps must be datetime"
    assert original_df[TIMESTAMP_COL].is_monotonic_increasing, "timestamps must be chronological"
    assert original_df[TIMESTAMP_COL].iloc[0] == pd.Timestamp("2019-11-26 09:35:00")
    assert original_df[TIMESTAMP_COL].iloc[-1] == pd.Timestamp("2025-09-17 16:00:00")
    numeric_values = original_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    assert np.isfinite(numeric_values).all(), "Kronos features must be finite"
    return original_df


def load_original_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the source CSV without modifying it."""
    original_df = pd.read_csv(csv_path)
    original_df[TIMESTAMP_COL] = pd.to_datetime(original_df[TIMESTAMP_COL])
    return validate_dataset(original_df)


def create_history_window(original_df: pd.DataFrame, target_start_index: int, lookback: int) -> pd.DataFrame:
    """Return the history immediately preceding a target window."""
    assert target_start_index > 0 and lookback > 0
    history_start_index = target_start_index - lookback
    assert history_start_index >= 0, "Insufficient history for requested lookback"
    history_df = original_df.iloc[history_start_index:target_start_index].copy()
    assert len(history_df) == lookback
    return history_df


def create_target_window(original_df: pd.DataFrame, target_start_index: int, prediction_length: int) -> pd.DataFrame:
    """Return a target window; callers enforce the development/final-test boundary."""
    assert target_start_index >= 0 and prediction_length > 0
    target_df = original_df.iloc[target_start_index:target_start_index + prediction_length].copy()
    assert len(target_df) == prediction_length
    return target_df


def prepare_kronos_input(history_df: pd.DataFrame, target_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Prepare Kronos input while preserving pandas Series timestamp accessors."""
    kronos_input = history_df.loc[:, FEATURE_COLUMNS].copy()
    x_timestamp = pd.to_datetime(history_df[TIMESTAMP_COL])
    y_timestamp = pd.to_datetime(target_df[TIMESTAMP_COL])
    assert isinstance(x_timestamp, pd.Series)
    assert isinstance(y_timestamp, pd.Series)
    assert pd.api.types.is_datetime64_any_dtype(x_timestamp)
    assert pd.api.types.is_datetime64_any_dtype(y_timestamp)
    assert kronos_input.shape[1] == len(FEATURE_COLUMNS)
    assert np.isfinite(kronos_input.to_numpy(dtype=float)).all()
    return kronos_input, x_timestamp, y_timestamp


def validate_prediction_shape(prediction: pd.DataFrame, prediction_length: int = PREDICTION_LENGTH) -> None:
    """Assert the model returned the approved six feature outputs."""
    assert prediction.shape == (prediction_length, len(FEATURE_COLUMNS)), (
        f"Expected prediction shape {(prediction_length, len(FEATURE_COLUMNS))}; got {prediction.shape}"
    )
    assert prediction.columns.tolist() == FEATURE_COLUMNS
