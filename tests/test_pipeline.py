import numpy as np

from the_invisible.data import add_measurement_noise, simulate_ensemble
from the_invisible.discovery import SINDyDiscovery
from the_invisible.metrics import (
    coefficient_relative_error,
    equation_recovery_f1,
    rollout_rmse,
)
from the_invisible.reliability import BootstrapConfig, BootstrapStabilityEngine, moving_block_indices
from the_invisible.systems import get_system


def _lv_data(noise=0.0, seed=0):
    s = get_system("lotka_volterra")
    t = np.arange(0, 20, 0.01)
    ics = [np.array(p) for p in [(1.5, 1), (2, 1.2), (1, 0.5), (3, 1), (1.2, 2), (2.5, 0.8)]]
    tr = simulate_ensemble(s, t, ics)
    if noise:
        rng = np.random.default_rng(seed)
        tr = tuple(add_measurement_noise(x, relative_noise=noise, rng=rng) for x in tr)
    return s, list(tr)


def test_noise_reproducible():
    _, tr = _lv_data()
    a = add_measurement_noise(tr[0], relative_noise=0.05, rng=np.random.default_rng(1))
    b = add_measurement_noise(tr[0], relative_noise=0.05, rng=np.random.default_rng(1))
    np.testing.assert_array_equal(a.x, b.x)


def test_clean_recovery():
    s, tr = _lv_data()
    r = SINDyDiscovery().fit(tr)
    m = equation_recovery_f1(r, s.ground_truth())
    assert m.f1 == 1.0
    assert coefficient_relative_error(r, s.ground_truth()) < 1e-3


def test_rollout_clean():
    s, tr = _lv_data()
    r = SINDyDiscovery().fit(tr)
    out = rollout_rmse(r, tr[:2], horizon=5.0)
    assert out.failed_rollouts == 0 and out.rmse < 1e-2


def test_bootstrap_shapes_and_range():
    s, tr = _lv_data()
    d = SINDyDiscovery()
    prep = d.prepare(tr)
    res = BootstrapStabilityEngine(d, BootstrapConfig(n_resamples=20)).run(prep)
    assert res.strategy == "trajectory"
    assert res.selection_frequency.shape == (2, len(prep.feature_names))
    assert res.selection_frequency.min() >= 0 and res.selection_frequency.max() <= 1


def test_block_indices():
    idx = moving_block_indices(100, 10, np.random.default_rng(0))
    assert idx.shape == (100,) and idx.min() >= 0 and idx.max() < 100
