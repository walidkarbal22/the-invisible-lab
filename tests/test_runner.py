import csv
from pathlib import Path

import pytest

from the_invisible.experiments.runner import (
    ExperimentConfig,
    classify_status,
    format_equations,
    run_experiment,
)

BENCHMARK = Path(__file__).resolve().parents[1] / "experiments" / "results" / "benchmark.csv"


def test_runner_matches_published_benchmark():
    """A single experiment must reproduce the stored benchmark row."""
    result = run_experiment(ExperimentConfig("lotka_volterra", 0.05, 11, 0.05, 200, 42))
    with open(BENCHMARK) as f:
        row = next(r for r in csv.DictReader(f) if r["system"] == "lotka_volterra" and float(r["noise"]) == 0.05)
    assert result.metrics["support_f1"] == pytest.approx(float(row["support_f1"]), abs=1e-4)
    assert result.metrics["coef_error"] == pytest.approx(float(row["coef_error"]), abs=1e-4)
    assert result.metrics["rollout_nrmse"] == pytest.approx(float(row["rollout_nrmse"]), abs=1e-4)


def test_invalid_window_rejected():
    with pytest.raises(ValueError):
        run_experiment(ExperimentConfig(window=10))


def test_status_thresholds():
    assert classify_status(1.0) == "Exact support recovery"
    assert classify_status(0.7) == "Partial recovery"
    assert classify_status(0.2) == "Recovery failed"


def test_format_equations():
    import numpy as np

    lines = format_equations(("x",), ("x", "x^2"), np.array([[-1.5, 0.0]]))
    assert lines == ["d(x)/dt = -1.5 x"]
