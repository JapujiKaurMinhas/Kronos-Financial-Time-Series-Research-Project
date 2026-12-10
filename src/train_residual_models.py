"""Phase 4: chronological, development-only residual model selection."""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42
FINAL_TEST_START_INDEX = 75129
VALIDATION_FRACTION = 0.20
TARGET = "close_residual"
EFFECTIVE_MAE_TIE_TOLERANCE = 1e-6
EXCLUDED_COLUMNS = {
    TARGET, "actual_close", "target_timestamp", "target_index",
    "forecast_origin_index", "forecast_origin_timestamp",
}


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    raise TypeError(f"Not JSON serializable: {type(value)!r}")


def _metrics(actual: pd.Series | np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(mean_squared_error(actual, prediction) ** 0.5),
        "r2": float(r2_score(actual, prediction)),
    }


def _validate_residual_dataset(residual_df: pd.DataFrame, feature_names: list[str]) -> dict[str, object]:
    required_columns = set(feature_names) | {TARGET, "target_timestamp", "target_index"}
    assert required_columns.issubset(residual_df.columns), "Residual dataset is missing required columns"
    assert len(residual_df) == 2400, f"Expected 2400 Phase 3 rows; found {len(residual_df)}"
    assert len(feature_names) == 32, f"Expected 32 approved features; found {len(feature_names)}"
    assert residual_df["target_timestamp"].is_monotonic_increasing, "Residual rows are not chronological"
    assert residual_df["target_index"].max() <= 75120, "Unexpected Phase 3 maximum target index"
    assert residual_df["target_index"].max() < FINAL_TEST_START_INDEX, "Final-test row present"
    numeric_columns = feature_names + [TARGET, "actual_close", "kronos_predicted_close"]
    assert residual_df[numeric_columns].notna().all().all(), "NaN values found"
    assert np.isfinite(residual_df[numeric_columns].to_numpy(dtype=float)).all(), "Infinite values found"
    assert not residual_df.duplicated(["forecast_origin_index", "target_timestamp"]).any(), "Duplicate target timestamp within origin"
    return {
        "file_exists": True, "dataset_rows": len(residual_df), "feature_count": len(feature_names),
        "target_present": TARGET in residual_df.columns, "nan_count": int(residual_df.isna().sum().sum()),
        "infinite_count": 0, "chronological_ordering": True,
        "max_target_index": int(residual_df["target_index"].max()),
        "final_test_start_index": FINAL_TEST_START_INDEX, "final_test_rows_used": 0,
    }


def _candidate_models() -> list[tuple[str, dict[str, object], object]]:
    candidates: list[tuple[str, dict[str, object], object]] = [
        ("DummyRegressor", {"strategy": "mean"}, DummyRegressor(strategy="mean")),
    ]
    for alpha in [0.01, 0.1, 1, 10, 100]:    # 1. Regularized Linear Model with Pipeline
        candidates.append(("Ridge", {"alpha": alpha}, Pipeline([
            ("scaler", StandardScaler()), ("model", Ridge(alpha=alpha)),
        ])))
    for max_depth in [5, 10, None]:  # 2. Non-linear Ensembles (Random Forest & HistGradientBoosting)
        for min_samples_leaf in [1, 2, 5]:
            parameters = {"n_estimators": 100, "max_depth": max_depth,
                          "min_samples_leaf": min_samples_leaf, "random_state": RANDOM_SEED,
                          "n_jobs": -1}
            candidates.append(("RandomForestRegressor", parameters, RandomForestRegressor(**parameters)))
    for learning_rate in [0.03, 0.05, 0.1]:
        for max_iter in [100, 200]:
            for max_leaf_nodes in [15, 31]:
                for l2_regularization in [0, 1]:
                    parameters = {"learning_rate": learning_rate, "max_iter": max_iter,
                                  "max_leaf_nodes": max_leaf_nodes, "l2_regularization": l2_regularization,
                                  "random_state": RANDOM_SEED}
                    candidates.append(("HistGradientBoostingRegressor", parameters,
                                       HistGradientBoostingRegressor(**parameters)))
    return candidates


def _feature_importance(model: object, model_name: str, validation_features: pd.DataFrame,
                        validation_target: pd.Series, feature_names: list[str]) -> pd.DataFrame:
    if model_name == "Ridge": #Feature Importance via Standardized Coefficients
        importance = np.abs(model.named_steps["model"].coef_)
        method = "absolute standardized Ridge coefficient"
    elif model_name == "RandomForestRegressor": # 
        importance = model.feature_importances_
        method = "impurity-based feature importance"
    elif model_name == "HistGradientBoostingRegressor":
        permutation = permutation_importance(model, validation_features, validation_target,
                                             scoring="neg_mean_absolute_error", n_repeats=10,
                                             random_state=RANDOM_SEED, n_jobs=-1)
        importance = permutation.importances_mean
        method = "validation permutation importance (negative-MAE decrease)"
    else:
        importance = np.zeros(len(feature_names))
        method = "not applicable: constant baseline"
    return pd.DataFrame({"feature": feature_names, "importance": importance, "method": method}).sort_values(
        "importance", ascending=False, kind="stable").reset_index(drop=True)


def train_phase4(project_root: str | Path = ".") -> dict[str, object]:
    """Validate, train, select, and save a development-only residual model."""
    project_root = Path(project_root).resolve()
    dataset_dir = project_root / "experiments" / "ml_enhancement" / "residual_dataset"
    results_dir = project_root / "results" / "ml_validation"
    models_dir = project_root / "experiments" / "ml_enhancement" / "models"
    dataset_path = dataset_dir / "residual_training_dataset.csv"
    metadata_path = dataset_dir / "residual_dataset_metadata.json"
    assert dataset_path.exists() and metadata_path.exists(), "Phase 3 artifacts are required"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    feature_names = metadata["feature_names"]
    residual_df = pd.read_csv(dataset_path, parse_dates=["forecast_origin_timestamp", "target_timestamp"])
    safety_report = _validate_residual_dataset(residual_df, feature_names)
    assert not (set(feature_names) & EXCLUDED_COLUMNS), "Excluded target or identifier used as a feature"
    # Chronological 80/20 train/validation split
    split_index = int(len(residual_df) * (1 - VALIDATION_FRACTION))
    training_df = residual_df.iloc[:split_index].copy()
    validation_df = residual_df.iloc[split_index:].copy()
    assert training_df["target_timestamp"].max() < validation_df["target_timestamp"].min(), "Split is not temporal"
    training_features, validation_features = training_df[feature_names], validation_df[feature_names]
    training_target, validation_target = training_df[TARGET], validation_df[TARGET]

    comparison_rows: list[dict[str, object]] = []
    fitted_candidates: list[tuple[dict[str, object], object]] = []
    for model_name, parameters, candidate_model in _candidate_models():# Train all candidates and record validation metrics
        started = time.perf_counter()
        candidate_model.fit(training_features, training_target)
        fit_seconds = time.perf_counter() - started
        candidate_metrics = _metrics(validation_target, candidate_model.predict(validation_features))
        row = {"model": model_name, "parameters": json.dumps(parameters, sort_keys=True),
               "validation_mae": candidate_metrics["mae"], "validation_rmse": candidate_metrics["rmse"],
               "validation_r2": candidate_metrics["r2"], "training_seconds": fit_seconds}
        comparison_rows.append(row)
        fitted_candidates.append((row, candidate_model))

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        ["validation_mae", "training_seconds", "model"], kind="stable").reset_index(drop=True)
    simplicity_rank = {"DummyRegressor": 0, "Ridge": 1, "RandomForestRegressor": 2,
                       "HistGradientBoostingRegressor": 2}
    lowest_mae = float(comparison_df["validation_mae"].iloc[0])# Selection Logic: Minimum Validation MAE + Simplicity Preference 
    effective_ties = comparison_df[
        comparison_df["validation_mae"] <= lowest_mae + EFFECTIVE_MAE_TIE_TOLERANCE
    ].copy()
    effective_ties["_simplicity_rank"] = effective_ties["model"].map(simplicity_rank)
    best_row = effective_ties.sort_values(
        ["_simplicity_rank", "training_seconds", "model"], kind="stable"
    ).iloc[0].drop(labels="_simplicity_rank").to_dict()
    selected_model = next(model for row, model in fitted_candidates
                          if row["model"] == best_row["model"] and row["parameters"] == best_row["parameters"])
    selected_parameters = json.loads(str(best_row["parameters"]))
    selected_prediction = selected_model.predict(validation_features)
    residual_metrics = _metrics(validation_target, selected_prediction)
    kronos_metrics = _metrics(validation_df["actual_close"], validation_df["kronos_predicted_close"])
    enhanced_prediction = validation_df["kronos_predicted_close"].to_numpy() + selected_prediction
    enhanced_metrics = _metrics(validation_df["actual_close"], enhanced_prediction)
    mae_improvement = kronos_metrics["mae"] - enhanced_metrics["mae"]
    improvement_percent = 100 * mae_improvement / kronos_metrics["mae"]
    importance_df = _feature_importance(selected_model, str(best_row["model"]), validation_features,
                                        validation_target, feature_names)

    # Refit only the chosen, already-selected configuration on all Phase 3 development rows for later frozen use.
    # Reconstruct cleanly instead of reusing the validation-fitted estimator.
    final_model = next(candidate for name, parameters, candidate in _candidate_models()
                       if name == best_row["model"] and json.dumps(parameters, sort_keys=True) == best_row["parameters"])
    full_refit_started = time.perf_counter()
    final_model.fit(residual_df[feature_names], residual_df[TARGET])
    full_refit_seconds = time.perf_counter() - full_refit_started

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(results_dir / "phase4_model_comparison.csv", index=False)
    (results_dir / "phase4_model_comparison.json").write_text(
        json.dumps(comparison_df.to_dict(orient="records"), indent=2, default=_json_default), encoding="utf-8")
    importance_df.to_csv(results_dir / "phase4_feature_importance.csv", index=False)
    validation_results = {
        "residual_model_validation_metrics": residual_metrics,
        "kronos_validation_metrics": kronos_metrics,
        "enhanced_validation_metrics": enhanced_metrics,
        "mae_improvement": mae_improvement, "mae_improvement_percent": improvement_percent,
        "mape_note": "MAPE is omitted for residual targets because zero and near-zero residuals make it misleading.",
    }
    (results_dir / "phase4_validation_results.json").write_text(
        json.dumps(validation_results, indent=2, default=_json_default), encoding="utf-8")
    leakage_audit = {
        "final_test_rows_used": 0, "final_test_features_used": 0, "random_shuffle": False,
        "chronological_split": True, "future_features": False, "GA_rerun": False,
        "original_csv_modified": False, "passed": True,
    }
    (results_dir / "phase4_leakage_audit.json").write_text(json.dumps(leakage_audit, indent=2), encoding="utf-8")
    model_metadata = {
        "model_name": best_row["model"], "hyperparameters": selected_parameters,
        "selection_criterion": "lowest chronological development-validation MAE; candidates within 1e-6 MAE are effectively tied and the simpler model is preferred",
        "training_rows_for_selection": len(training_df), "validation_rows": len(validation_df),
        "final_refit_rows": len(residual_df), "feature_list": feature_names, "target": TARGET,
        "random_seed": RANDOM_SEED, "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "validation_metrics": residual_metrics, "full_development_refit_seconds": full_refit_seconds,
        "python_version": sys.version, "scikit_learn_version": sklearn.__version__, "device": "CPU",
    }
    joblib.dump(final_model, models_dir / "best_residual_model.joblib")
    (models_dir / "best_model_metadata.json").write_text(json.dumps(model_metadata, indent=2, default=_json_default), encoding="utf-8")
    report = {
        "dataset_safety_report": safety_report,
        "split": {"training_rows": len(training_df), "validation_rows": len(validation_df),
                  "training_start_timestamp": training_df["target_timestamp"].min(),
                  "training_end_timestamp": training_df["target_timestamp"].max(),
                  "validation_start_timestamp": validation_df["target_timestamp"].min(),
                  "validation_end_timestamp": validation_df["target_timestamp"].max()},
        "models_evaluated": len(comparison_df), "best_model": best_row["model"],
        "best_hyperparameters": selected_parameters, "best_validation_metrics": residual_metrics,
        "validation_results": validation_results, "top_feature_importance": importance_df.head(10).to_dict(orient="records"),
        "candidate_training_seconds": float(comparison_df["training_seconds"].sum()),
        "full_development_refit_seconds": full_refit_seconds, "leakage_audit_result": "passed",
        "final_test_rows_used": 0, "ga_rerun": False, "ml_training_on_final_test": False,
    }
    (results_dir / "phase4_report.json").write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
    print(json.dumps({"safety_report": safety_report, "split": report["split"], "best_model": report["best_model"],
                      "best_hyperparameters": selected_parameters, "validation_results": validation_results,
                      "candidate_training_seconds": report["candidate_training_seconds"]}, indent=2, default=_json_default))
    return report


if __name__ == "__main__":
    train_phase4()
