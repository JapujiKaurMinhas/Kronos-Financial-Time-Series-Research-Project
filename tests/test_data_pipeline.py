from pathlib import Path

import pandas as pd

from src.data_pipeline import (DEVELOPMENT_LAST_INDEX, EXPECTED_COLUMNS, EXPECTED_ROWS,
                               FEATURE_COLUMNS, PREDICTION_LENGTH, create_history_window,
                               create_target_window, load_original_dataset, prepare_kronos_input)


CSV_PATH = Path("data/raw/HK_ali_09988_kline_5min_all.csv")


def test_dataset_schema_and_rows():
    original_df = load_original_dataset(CSV_PATH)
    assert len(original_df) == EXPECTED_ROWS
    assert original_df.columns.tolist() == EXPECTED_COLUMNS
    assert "timestamps" in original_df and "timestamp" not in original_df
    assert original_df["timestamps"].is_monotonic_increasing


def test_safe_kronos_development_input():
    original_df = load_original_dataset(CSV_PATH)
    target_start_index = DEVELOPMENT_LAST_INDEX - PREDICTION_LENGTH + 1
    history_df = create_history_window(original_df, target_start_index, 646)
    target_df = create_target_window(original_df, target_start_index, PREDICTION_LENGTH)
    kronos_input, x_timestamp, y_timestamp = prepare_kronos_input(history_df, target_df)
    assert len(history_df) == 646
    assert target_df.index.max() == DEVELOPMENT_LAST_INDEX
    assert isinstance(x_timestamp, pd.Series) and isinstance(y_timestamp, pd.Series)
    assert pd.api.types.is_datetime64_any_dtype(x_timestamp)
    assert pd.api.types.is_datetime64_any_dtype(y_timestamp)
    assert kronos_input.columns.tolist() == FEATURE_COLUMNS
    assert kronos_input.shape == (646, 6)
