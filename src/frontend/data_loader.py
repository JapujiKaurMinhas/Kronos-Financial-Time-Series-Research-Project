"""Load and validate saved research artifacts without modifying them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file_handle:
        return json.load(file_handle)


def load_dashboard_data(project_root: str | Path) -> dict[str, object]:
    """Return saved artifacts required by the read-only Streamlit dashboard."""
    project_root = Path(project_root).resolve()
    final_dir = project_root / "results" / "final_evaluation"
    validation_dir = project_root / "results" / "ml_validation"
    model_dir = project_root / "experiments" / "ml_enhancement" / "models"
    required_paths = [
        final_dir / "final_test_predictions.csv", final_dir / "final_test_comparison.csv", final_dir / "final_test_metrics.json", final_dir / "final_test_report.json", final_dir / "final_test_leakage_audit.json", final_dir / "final_test_config.json",
        validation_dir / "phase4_model_comparison.csv", validation_dir / "phase4_validation_results.json", validation_dir / "phase4_feature_importance.csv", validation_dir / "phase4_report.json", validation_dir / "phase5_hybrid_validation.csv", validation_dir / "phase5_hybrid_validation.json", validation_dir / "phase5_hybrid_report.json", validation_dir / "phase5_leakage_audit.json",
        model_dir / "best_model_metadata.json",
    ]
    missing_paths = [str(path.relative_to(project_root)) for path in required_paths if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(f"Required research artifacts are missing: {missing_paths}")
    final_predictions = pd.read_csv(final_dir / "final_test_predictions.csv", parse_dates=["timestamps"])
    final_comparison = pd.read_csv(final_dir / "final_test_comparison.csv")
    assert len(final_predictions) == 120, "Frozen final predictions must contain exactly 120 rows"
    assert final_predictions["timestamps"].is_monotonic_increasing
    assert pd.api.types.is_datetime64_any_dtype(final_predictions["timestamps"])
    required_prediction_columns = {"timestamps", "actual_close", "predicted_close", "predicted_residual", "hybrid_predicted_close"}
    assert required_prediction_columns.issubset(final_predictions.columns)
    numeric_columns = final_predictions.drop(columns="timestamps")
    assert numeric_columns.notna().all().all() and np.isfinite(numeric_columns.to_numpy(float)).all()
    return {
        "final_predictions": final_predictions, "final_comparison": final_comparison,
        "final_metrics": _read_json(final_dir / "final_test_metrics.json"),
        "final_report": _read_json(final_dir / "final_test_report.json"),
        "final_audit": _read_json(final_dir / "final_test_leakage_audit.json"),
        "final_config": _read_json(final_dir / "final_test_config.json"),
        "phase4_comparison": pd.read_csv(validation_dir / "phase4_model_comparison.csv"),
        "phase4_results": _read_json(validation_dir / "phase4_validation_results.json"),
        "feature_importance": pd.read_csv(validation_dir / "phase4_feature_importance.csv"),
        "phase4_report": _read_json(validation_dir / "phase4_report.json"),
        "phase5_validation": pd.read_csv(validation_dir / "phase5_hybrid_validation.csv", parse_dates=["target_timestamp"]),
        "phase5_results": _read_json(validation_dir / "phase5_hybrid_validation.json"),
        "phase5_report": _read_json(validation_dir / "phase5_hybrid_report.json"),
        "phase5_audit": _read_json(validation_dir / "phase5_leakage_audit.json"),
        "model_metadata": _read_json(model_dir / "best_model_metadata.json"),
    }
