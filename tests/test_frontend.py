"""Basic read-only dashboard artifact tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.frontend.data_loader import load_dashboard_data


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_dashboard_imports() -> None:
    import app
    assert callable(app.render_app)


def test_dashboard_loads_frozen_artifacts_without_writes() -> None:
    watched_paths = [PROJECT_ROOT / "results" / "final_evaluation" / name for name in ["final_test_predictions.csv", "final_test_metrics.json", "final_test_report.json", "final_test_leakage_audit.json"]]
    before = {path: _digest(path) for path in watched_paths}
    dashboard_data = load_dashboard_data(PROJECT_ROOT)
    after = {path: _digest(path) for path in watched_paths}
    assert before == after
    assert len(dashboard_data["final_predictions"]) == 120
    assert dashboard_data["final_predictions"]["timestamps"].notna().all()
    assert {"actual_close", "predicted_close", "hybrid_predicted_close"}.issubset(dashboard_data["final_predictions"].columns)
    assert dashboard_data["final_audit"]["final_test_rows_used"] == 120
    assert dashboard_data["final_metrics"]["kronos"]["mae"] == 0.7999157109781901
