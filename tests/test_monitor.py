import numpy as np
import pandas as pd
import pytest

from src.monitoring.monitor import (
    ModelMonitor,
    MonitoringMetrics,
    calculate_classification_metrics,
)


def metrics(accuracy):
    return MonitoringMetrics(accuracy, 0.8, 0.8, 0.8, 0.0, 0.0)


def test_compute_drift_against_constructor_baseline():
    baseline = pd.DataFrame(
        {"x": [1.0, 2.0, 3.0], "n": [1, 2, 3], "c": ["a", "b", "c"]}
    )
    current = pd.DataFrame({"x": [3.0, 4.0, 5.0], "n": [1, 2, 3], "c": ["a", "a", "a"]})
    drift = ModelMonitor(baseline).compute_drift(current)
    assert drift == {"x_drift": pytest.approx(2.0), "n_drift": pytest.approx(0.0)}


def test_compute_drift_with_explicit_baseline_and_int32():
    baseline = pd.DataFrame({"x": np.array([0, 2], dtype=np.int32)})
    current = pd.DataFrame({"x": np.array([10, 10], dtype=np.int32)})
    drift = ModelMonitor().compute_drift(current, baseline)
    assert drift["x_drift"] == pytest.approx(9 / np.std([0, 2], ddof=1))


def test_check_drift_threshold():
    monitor = ModelMonitor()
    assert monitor.check_drift_threshold({"a_drift": 3.0, "b_drift": 1.0}) == [
        "a_drift"
    ]


def test_report_flags_accuracy_drop():
    monitor = ModelMonitor()
    assert monitor.generate_report()["current_metrics"] is None

    monitor.log_metrics(metrics(0.9))
    monitor.log_metrics(metrics(0.8))
    report = monitor.generate_report()
    assert report["historical_metrics"] == 2
    assert report["current_metrics"]["accuracy"] == 0.8
    assert len(report["drift_alerts"]) == 1


def test_classification_metrics():
    result = calculate_classification_metrics(
        np.array([0, 1, 1, 0]), np.array([0, 1, 0, 0])
    )
    assert result["accuracy"] == 0.75
    assert set(result) >= {"precision", "recall", "f1_score"}
