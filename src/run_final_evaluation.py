"""Phase 6: one frozen 120-step GA-Kronos plus Ridge final evaluation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

from data_pipeline import FEATURE_COLUMNS, create_history_window, create_target_window, load_original_dataset, validate_prediction_shape
from generate_residual_dataset import (FEATURE_NAMES, HORIZON, LOOKBACK, MODEL_ID, SAMPLE_COUNT,
                                       TEMPERATURE, TOKENIZER_ID, TOP_K, TOP_P, _causal_market_features,
                                       _safe_ratio)

TEST_START_INDEX = 75129
EXPECTED_TARGET_LAST_INDEX = 75248


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"Unsupported JSON value: {type(value)!r}")


def _metrics(actual_close: pd.Series, predicted_close: pd.Series, prior_actual_close: pd.Series) -> dict[str, float]:
    actual_values = actual_close.to_numpy(dtype=float)
    prediction_values = predicted_close.to_numpy(dtype=float)
    prior_values = prior_actual_close.to_numpy(dtype=float)
    assert np.all(actual_values != 0), "MAPE is undefined for zero actual close"
    actual_direction = np.sign(actual_values - prior_values)
    prediction_direction = np.sign(prediction_values - prior_values)
    return {
        "mae": float(mean_absolute_error(actual_values, prediction_values)),
        "rmse": float(mean_squared_error(actual_values, prediction_values) ** 0.5),
        "mape_percent": float(np.mean(np.abs((actual_values - prediction_values) / actual_values)) * 100),
        "directional_accuracy": float(np.mean(actual_direction == prediction_direction)),
    }


def run_final_evaluation(project_root: str | Path = ".") -> dict[str, object]:
    """Run the single authorized frozen final forecast and residual correction."""
    project_root = Path(project_root).resolve()
    results_dir = project_root / "results" / "final_evaluation"
    model_path = project_root / "experiments" / "ml_enhancement" / "models" / "best_residual_model.joblib"
    model_metadata_path = project_root / "experiments" / "ml_enhancement" / "models" / "best_model_metadata.json"
    source_path = project_root / "data" / "raw" / "HK_ali_09988_kline_5min_all.csv"
    kronos_source = project_root / "src" / "kronos"
    assert model_path.exists() and model_metadata_path.exists(), "Selected Phase 4 model artifacts are missing"
    model_metadata = json.loads(model_metadata_path.read_text(encoding="utf-8"))
    assert model_metadata["model_name"] == "Ridge" and model_metadata["hyperparameters"] == {"alpha": 100}
    assert model_metadata["feature_list"] == FEATURE_NAMES
    best_residual_model = joblib.load(model_path)
    assert best_residual_model.named_steps["model"].alpha == 100

    # Source CSV is read only; only history and the authorized first 120 final target rows are extracted.
    original_df = load_original_dataset(source_path)
    assert len(original_df) == 93912
    assert original_df.columns.tolist() == ["timestamps", "open", "close", "high", "low", "volume", "amount"]
    assert original_df["timestamps"].is_monotonic_increasing
    history_df = create_history_window(original_df, TEST_START_INDEX, LOOKBACK)
    target_df = create_target_window(original_df, TEST_START_INDEX, HORIZON)
    assert history_df.index.min() == 74483 and history_df.index.max() == 75128
    assert target_df.index.min() == TEST_START_INDEX and target_df.index.max() == EXPECTED_TARGET_LAST_INDEX
    assert len(history_df) == LOOKBACK and len(target_df) == HORIZON
    assert history_df.index.max() < target_df.index.min()

    kronos_input = history_df.loc[:, FEATURE_COLUMNS].copy()
    assert kronos_input.shape == (LOOKBACK, 6)
    assert np.isfinite(kronos_input.to_numpy(dtype=float)).all()
    x_timestamp = pd.to_datetime(history_df["timestamps"])
    y_timestamp = pd.to_datetime(target_df["timestamps"])
    assert isinstance(x_timestamp, pd.Series) and isinstance(y_timestamp, pd.Series)
    assert pd.api.types.is_datetime64_any_dtype(x_timestamp) and pd.api.types.is_datetime64_any_dtype(y_timestamp)
    for timestamp_series in [x_timestamp, y_timestamp]:
        timestamp_series.dt.minute
        timestamp_series.dt.hour
        timestamp_series.dt.weekday

    if str(kronos_source) not in sys.path:
        sys.path.insert(0, str(kronos_source))
    from model import Kronos, KronosPredictor, KronosTokenizer

    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_ID).to("cpu").eval()
    model = Kronos.from_pretrained(MODEL_ID).to("cpu").eval()
    predictor = KronosPredictor(model=model, tokenizer=tokenizer, device="cpu", max_context=512, clip=5)
    torch.manual_seed(42)
    started = time.perf_counter()
    final_predictions = predictor.predict(kronos_input, x_timestamp, y_timestamp, HORIZON,
                                         T=TEMPERATURE, top_k=TOP_K, top_p=TOP_P,
                                         sample_count=SAMPLE_COUNT, verbose=False)
    runtime_seconds = time.perf_counter() - started
    validate_prediction_shape(final_predictions, HORIZON)
    assert final_predictions.columns.tolist() == FEATURE_COLUMNS

    causal_features = _causal_market_features(history_df)
    feature_rows: list[dict[str, float]] = []
    previous_prediction = float(history_df["close"].iloc[-1])
    for row_number, target_timestamp in enumerate(y_timestamp, start=1):
        kronos_close_prediction = float(final_predictions["close"].iloc[row_number - 1])
        feature_rows.append({
            **causal_features, "minute": int(target_timestamp.minute), "hour": int(target_timestamp.hour),
            "weekday": int(target_timestamp.weekday()), "kronos_predicted_close": kronos_close_prediction,
            "kronos_predicted_return": _safe_ratio(kronos_close_prediction, previous_prediction) - 1.0,
            "forecast_horizon_step": row_number, "forecast_progress": row_number / HORIZON,
        })
        previous_prediction = kronos_close_prediction
    ml_feature_frame = pd.DataFrame(feature_rows, columns=FEATURE_NAMES)
    assert ml_feature_frame.columns.tolist() == FEATURE_NAMES
    assert ml_feature_frame.notna().all().all() and np.isfinite(ml_feature_frame.to_numpy(dtype=float)).all()
    predicted_residual = best_residual_model.predict(ml_feature_frame) # 1. Predict the expected residual error using the trained ML model
    assert np.isfinite(predicted_residual).all()

    comparison_df = pd.DataFrame({"timestamps": y_timestamp.to_numpy()})
    for column in FEATURE_COLUMNS:
        comparison_df[f"actual_{column}"] = target_df[column].to_numpy()
        comparison_df[f"predicted_{column}"] = final_predictions[column].to_numpy()
    comparison_df["predicted_residual"] = predicted_residual
    comparison_df["hybrid_predicted_close"] = comparison_df["predicted_close"] + comparison_df["predicted_residual"] # 2. Additive Hybrid Combination
    assert len(comparison_df) == HORIZON and comparison_df["timestamps"].equals(y_timestamp.reset_index(drop=True))
    assert comparison_df.notna().all().all()
    assert np.isfinite(comparison_df.drop(columns="timestamps").to_numpy(dtype=float)).all()
    assert np.abs(comparison_df["hybrid_predicted_close"] -
                  (comparison_df["predicted_close"] + comparison_df["predicted_residual"])).max() < 1e-12

    prior_actual_close = pd.concat([history_df["close"].tail(1), target_df["close"].iloc[:-1]], ignore_index=True)
    kronos_metrics = _metrics(comparison_df["actual_close"], comparison_df["predicted_close"], prior_actual_close)
    hybrid_metrics = _metrics(comparison_df["actual_close"], comparison_df["hybrid_predicted_close"], prior_actual_close)
    improvements = {
        "mae": kronos_metrics["mae"] - hybrid_metrics["mae"],
        "rmse": kronos_metrics["rmse"] - hybrid_metrics["rmse"],
        "mape_percentage_points": kronos_metrics["mape_percent"] - hybrid_metrics["mape_percent"],
        "directional_accuracy_percentage_points": 100 * (hybrid_metrics["directional_accuracy"] - kronos_metrics["directional_accuracy"]),
        "mae_percent": 100 * (kronos_metrics["mae"] - hybrid_metrics["mae"]) / kronos_metrics["mae"],
        "rmse_percent": 100 * (kronos_metrics["rmse"] - hybrid_metrics["rmse"]) / kronos_metrics["rmse"],
        "mape_percent": 100 * (kronos_metrics["mape_percent"] - hybrid_metrics["mape_percent"]) / kronos_metrics["mape_percent"],
    }
    development_mae_improvement_percent = 4.66616096274324
    final_result = "improved" if improvements["mae"] > 0 else "unchanged" if improvements["mae"] == 0 else "worsened"

    results_dir.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(results_dir / "final_test_predictions.csv", index=False)
    comparison_table = pd.DataFrame([
        {"model": "GA-Optimized Kronos", **kronos_metrics},
        {"model": "GA-Optimized Kronos + ML Residual Correction", **hybrid_metrics},
    ])
    comparison_table.to_csv(results_dir / "final_test_comparison.csv", index=False)
    config = {"lookback": LOOKBACK, "prediction_length": HORIZON, "temperature": TEMPERATURE,
              "top_p": TOP_P, "top_k": TOP_K, "sample_count": SAMPLE_COUNT, "model": MODEL_ID,
              "tokenizer": TOKENIZER_ID, "device": "cpu", "history_indices": [74483, 75128],
              "target_indices": [TEST_START_INDEX, EXPECTED_TARGET_LAST_INDEX]}
    (results_dir / "final_test_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics = {"kronos": kronos_metrics, "hybrid": hybrid_metrics, "improvements": improvements,
               "directional_accuracy_definition": "mean(sign(actual_close[t] - actual_close[t-1]) == sign(predicted_close[t] - actual_close[t-1]))"}
    (results_dir / "final_test_metrics.json").write_text(json.dumps(metrics, indent=2, default=_json_default), encoding="utf-8")
    audit = {"final_test_rows_used": HORIZON, "final_target_indices": [TEST_START_INDEX, EXPECTED_TARGET_LAST_INDEX],
             "observations_after_75248_used": 0, "GA_rerun": False, "ml_retraining_on_final_test": False,
             "ml_hyperparameter_tuning_on_final_test": False, "final_test_labels_used_for_model_selection": False,
             "original_csv_modified": False, "timestamp_mismatch": 0, "nan_count": 0, "infinite_count": 0,
             "kronos_forecasts_run": 1, "passed": True}
    (results_dir / "final_test_leakage_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axis = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
    axis.plot(comparison_df["timestamps"], comparison_df["actual_close"], label="Actual close", color="#111827", linewidth=2)
    axis.plot(comparison_df["timestamps"], comparison_df["predicted_close"], label="GA-Optimized Kronos", color="#2563eb", linewidth=1.5)
    axis.plot(comparison_df["timestamps"], comparison_df["hybrid_predicted_close"], label="Kronos + Ridge correction", color="#dc2626", linewidth=1.5)
    axis.set(title="Frozen Final-Test Close Forecasts", xlabel="Timestamp", ylabel="Close price")
    axis.legend(frameon=True)
    figure.autofmt_xdate()
    figure.savefig(results_dir / "final_test_plot.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    report = {"phase": "Phase 6 frozen final-test evaluation", "status": "completed", "dataset_rows": 93912,
              "development_boundary": 75128, "final_test_indices": [TEST_START_INDEX, EXPECTED_TARGET_LAST_INDEX],
              "final_test_observations": HORIZON, "configuration": config, "ml_model": "Ridge alpha=100",
              "development_validation": {"kronos_mae": 2.1782148058471678, "hybrid_mae": 2.0765757968920338,
                                           "mae_improvement_percent": development_mae_improvement_percent},
              "frozen_final_test": metrics, "final_test_interpretation": final_result,
              "generalization_statement": "ML improved final-test MAE relative to Kronos." if final_result == "improved" else "ML did not improve final-test MAE relative to Kronos.",
              "kronos_runtime_seconds": runtime_seconds, "leakage_audit_result": "passed"}
    (results_dir / "final_test_report.json").write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
    print(json.dumps(report, indent=2, default=_json_default))
    return report


if __name__ == "__main__":
    run_final_evaluation()
