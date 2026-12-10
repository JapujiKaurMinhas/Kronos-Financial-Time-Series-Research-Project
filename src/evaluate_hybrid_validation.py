"""Phase 5 development-only hybrid Kronos plus Ridge validation evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error

FINAL_TEST_START_INDEX = 75129
VALIDATION_ROWS = 480
TARGET = "close_residual"


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"Unsupported JSON value: {type(value)!r}")


def _error_metrics(actual: pd.Series, prediction: pd.Series | np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(mean_squared_error(actual, prediction) ** 0.5),
    }


def _directional_accuracy(actual: pd.Series, prediction: pd.Series,
                          previous_actual: pd.Series) -> float:
    """Mean equality of sign(actual[t]-actual[t-1]) and sign(predicted[t]-actual[t-1])."""
    actual_direction = np.sign(actual.to_numpy() - previous_actual.to_numpy())
    prediction_direction = np.sign(prediction.to_numpy() - previous_actual.to_numpy())
    return float(np.mean(actual_direction == prediction_direction))


def evaluate_phase5(project_root: str | Path = ".") -> dict[str, object]:
    """Evaluate the fixed residual architecture on the Phase 4 held-out development rows."""
    project_root = Path(project_root).resolve()
    dataset_dir = project_root / "experiments" / "ml_enhancement" / "residual_dataset"
    models_dir = project_root / "experiments" / "ml_enhancement" / "models"
    results_dir = project_root / "results" / "ml_validation"
    dataset_path = dataset_dir / "residual_training_dataset.csv"
    metadata_path = dataset_dir / "residual_dataset_metadata.json"
    model_path = models_dir / "best_residual_model.joblib"
    model_metadata_path = models_dir / "best_model_metadata.json"
    phase4_results_path = results_dir / "phase4_validation_results.json"
    comparison_path = results_dir / "phase4_model_comparison.csv"
    assert all(path.exists() for path in [dataset_path, metadata_path, model_path, model_metadata_path,
                                          phase4_results_path, comparison_path]), "Required Phase 3/4 artifact missing"

    dataset_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model_metadata = json.loads(model_metadata_path.read_text(encoding="utf-8"))
    feature_names = model_metadata["feature_list"]
    residual_df = pd.read_csv(dataset_path, parse_dates=["forecast_origin_timestamp", "target_timestamp"])
    best_residual_model = joblib.load(model_path)
    assert model_metadata["model_name"] == "Ridge" and model_metadata["hyperparameters"] == {"alpha": 100}
    assert best_residual_model.named_steps["model"].alpha == 100
    assert feature_names == dataset_metadata["feature_names"]
    assert len(residual_df) == 2400 and len(feature_names) == 32
    assert residual_df["target_timestamp"].is_monotonic_increasing
    assert residual_df["target_index"].max() == 75120
    assert residual_df["target_index"].max() < FINAL_TEST_START_INDEX
    assert residual_df[feature_names + [TARGET, "actual_close", "kronos_predicted_close"]].notna().all().all()
    assert np.isfinite(residual_df[feature_names + [TARGET, "actual_close", "kronos_predicted_close"]].to_numpy(float)).all()

    split_index = len(residual_df) - VALIDATION_ROWS
    training_df = residual_df.iloc[:split_index].copy()
    validation_df = residual_df.iloc[split_index:].copy()
    assert len(training_df) == 1920 and len(validation_df) == VALIDATION_ROWS
    assert training_df["target_timestamp"].max() < validation_df["target_timestamp"].min()

    # The persisted model is deliberately refit on all development rows for a later frozen phase.
    # Reusing it here would expose its fit to held-out validation labels, so clone its fixed configuration
    # and fit only the original chronological training partition. No hyperparameters are selected here.
    evaluation_model = clone(best_residual_model)
    evaluation_model.fit(training_df[feature_names], training_df[TARGET])
    predicted_residual = evaluation_model.predict(validation_df[feature_names])
    hybrid_predicted_close = validation_df["kronos_predicted_close"].to_numpy() + predicted_residual

    hybrid_validation_df = pd.DataFrame({
        "target_timestamp": validation_df["target_timestamp"].to_numpy(),
        "kronos_predicted_close": validation_df["kronos_predicted_close"].to_numpy(),
        "predicted_residual": predicted_residual,
        "hybrid_predicted_close": hybrid_predicted_close,
        "actual_close": validation_df["actual_close"].to_numpy(),
    })
    previous_actual = pd.concat([training_df["actual_close"].tail(1), validation_df["actual_close"].iloc[:-1]],
                                ignore_index=True)
    kronos_metrics = _error_metrics(hybrid_validation_df["actual_close"], hybrid_validation_df["kronos_predicted_close"])
    hybrid_metrics = _error_metrics(hybrid_validation_df["actual_close"], hybrid_validation_df["hybrid_predicted_close"])
    kronos_da = _directional_accuracy(hybrid_validation_df["actual_close"], hybrid_validation_df["kronos_predicted_close"], previous_actual)
    hybrid_da = _directional_accuracy(hybrid_validation_df["actual_close"], hybrid_validation_df["hybrid_predicted_close"], previous_actual)
    reconstruction_error = float(np.abs(
        hybrid_validation_df["hybrid_predicted_close"] -
        (hybrid_validation_df["kronos_predicted_close"] + hybrid_validation_df["predicted_residual"])
    ).max())
    assert reconstruction_error < 1e-12
    assert not hybrid_validation_df.isna().any().any()
    assert np.isfinite(hybrid_validation_df.drop(columns="target_timestamp").to_numpy(float)).all()
    assert hybrid_validation_df["target_timestamp"].is_monotonic_increasing
    assert not hybrid_validation_df["target_timestamp"].duplicated().any()

    mae_improvement = kronos_metrics["mae"] - hybrid_metrics["mae"]
    rmse_improvement = kronos_metrics["rmse"] - hybrid_metrics["rmse"]
    interpretation = "improved" if mae_improvement > 0 else "unchanged" if mae_improvement == 0 else "worsened"
    phase4_results = json.loads(phase4_results_path.read_text(encoding="utf-8"))
    assert abs(hybrid_metrics["mae"] - phase4_results["enhanced_validation_metrics"]["mae"]) < 1e-12

    results_dir.mkdir(parents=True, exist_ok=True)
    hybrid_validation_df.to_csv(results_dir / "phase5_hybrid_validation.csv", index=False)
    validation_json = {
        "validation_rows": len(hybrid_validation_df),
        "validation_start_timestamp": hybrid_validation_df["target_timestamp"].min(),
        "validation_end_timestamp": hybrid_validation_df["target_timestamp"].max(),
        "feature_count": len(feature_names), "model": "Ridge", "alpha": 100,
        "directional_accuracy_definition": "mean(sign(actual_close[t] - actual_close[t-1]) == sign(predicted_close[t] - actual_close[t-1]))",
        "kronos": {**kronos_metrics, "directional_accuracy": kronos_da},
        "hybrid": {**hybrid_metrics, "directional_accuracy": hybrid_da},
        "improvement": {
            "mae": mae_improvement, "rmse": rmse_improvement,
            "directional_accuracy": hybrid_da - kronos_da,
            "mae_percent": 100 * mae_improvement / kronos_metrics["mae"],
            "rmse_percent": 100 * rmse_improvement / kronos_metrics["rmse"],
        },
        "sanity_checks": {"maximum_absolute_reconstruction_error": reconstruction_error, "nan_count": 0,
                          "infinite_count": 0, "duplicate_timestamps": 0, "chronological_order": True},
    }
    (results_dir / "phase5_hybrid_validation.json").write_text(
        json.dumps(validation_json, indent=2, default=_json_default), encoding="utf-8")
    feature_effect_df = pd.DataFrame({
        "feature": feature_names,
        "standardized_coefficient": evaluation_model.named_steps["model"].coef_,
        "absolute_standardized_coefficient": np.abs(evaluation_model.named_steps["model"].coef_),
    }).sort_values("absolute_standardized_coefficient", ascending=False, kind="stable")
    feature_effect_df.to_csv(results_dir / "phase5_feature_effect_summary.csv", index=False)
    leakage_audit = {
        "final_test_rows_used": 0, "final_test_features_used": 0, "final_test_targets_used": 0,
        "GA_rerun": False, "random_shuffle": False, "chronological_validation": True,
        "future_features": False, "original_csv_modified": False, "phase3_dataset_modified": False,
        "phase4_model_modified": False, "saved_model_loaded_successfully": True,
        "saved_full_development_refit_not_used_for_validation_predictions": True, "passed": True,
    }
    (results_dir / "phase5_leakage_audit.json").write_text(json.dumps(leakage_audit, indent=2), encoding="utf-8")
    report = {
        "phase": "Phase 5 hybrid development validation", "status": "completed",
        "saved_model": {"loaded_successfully": True, "model": "Ridge", "alpha": 100,
                        "feature_list_verified": True},
        "validation": validation_json,
        "evaluation_model_protocol": "A temporary clone of the loaded alpha=100 Ridge was fit on the original 1920 chronological training rows; the saved all-development refit was not used on its own validation labels.",
        "research_interpretation": {
            "baseline_model": "GA-optimized Kronos", "residual_model": "Ridge alpha=100",
            "research_question": "Can ML learn systematic residual errors from GA-optimized Kronos and improve its forecasting performance?",
            "validation_result": interpretation,
            "scope": "Development validation only; no final-test generalization claim is made.",
        },
        "leakage_audit_result": "passed", "final_test_rows_used": 0, "ga_rerun": False,
    }
    (results_dir / "phase5_hybrid_report.json").write_text(
        json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
    print(json.dumps(report, indent=2, default=_json_default))
    return report


if __name__ == "__main__":
    evaluate_phase5()
