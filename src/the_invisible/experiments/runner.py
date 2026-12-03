"""Single-experiment runner shared by the benchmark script and the Studio app.

One experiment follows the fixed benchmark protocol: six training
trajectories and two held-out initial conditions per system, additive
Gaussian measurement noise, Savitzky-Golay differentiation, STLSQ and a
trajectory bootstrap. Only noise level, differentiation window, STLSQ
threshold, number of bootstrap resamples and the seed are configurable.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from .. import __version__
from ..data import add_measurement_noise, simulate_ensemble
from ..discovery import SINDyConfig, SINDyDiscovery
from ..discovery.differentiation import DifferentiationConfig
from ..metrics import (
    coefficient_relative_error,
    equation_recovery_f1,
    rollout_rmse,
    stability_scores,
)
from ..reliability import BootstrapConfig, BootstrapStabilityEngine
from ..systems import get_system

# name: (t_end, dt, training initial conditions, held-out initial conditions)
SETUP = {
    "damped_oscillator": (20.0, 0.02, [(1, 0), (0.5, 1), (-1, 0.5), (0.8, -0.8), (1.5, 0.2), (-0.5, -1)], [(0.9, 0.3), (-0.7, 0.6)]),
    "lotka_volterra": (20.0, 0.01, [(1.5, 1), (2, 1.2), (1, 0.5), (3, 1), (1.2, 2), (2.5, 0.8)], [(1.8, 1.1), (2.2, 0.9)]),
    "duffing": (20.0, 0.01, [(0.8, 0), (-0.8, 0.2), (1.2, 0), (0.3, 0.5), (-1.5, 0), (0.1, -0.4)], [(1.0, 0.1), (-0.5, 0.3)]),
    "lorenz": (4.0, 0.002, [(1, 1, 1), (-5, -6, 20), (8, 3, 25), (-2, 4, 15), (5, -8, 30), (0, 2, 10)], [(3, -4, 22), (-6, 5, 28)]),
    "sir": (40.0, 0.05, [(0.99, 0.01, 0), (0.95, 0.05, 0), (0.9, 0.1, 0), (0.8, 0.15, 0.05), (0.97, 0.02, 0.01), (0.85, 0.05, 0.1)], [(0.92, 0.06, 0.02), (0.98, 0.02, 0)]),
}

POLYORDER = 3


@dataclass(frozen=True)
class ExperimentConfig:
    system: str = "lotka_volterra"
    noise: float = 0.05
    window: int = 11
    threshold: float = 0.05
    n_boot: int = 200
    seed: int = 42


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    state_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    t: np.ndarray
    clean_train: list
    noisy_train: list
    test: list
    rollouts: list  # predicted held-out trajectories, None where integration failed
    horizon: float
    coefficients: np.ndarray
    true_coefficients: np.ndarray
    support: np.ndarray
    selection_frequency: np.ndarray
    ci_lower: np.ndarray
    ci_upper: np.ndarray
    metrics: dict
    status: str
    elapsed_s: float
    version: str = __version__


def classify_status(f1: float) -> str:
    """Descriptive status derived from support F1 only."""
    if f1 >= 0.999:
        return "Exact support recovery"
    if f1 >= 0.5:
        return "Partial recovery"
    return "Recovery failed"


def _rollout(coefficients, feature_keys, traj, horizon):
    from scipy.integrate import solve_ivp

    from ..metrics.rollout import evaluate_rhs

    mask = traj.t <= traj.t[0] + horizon
    t, x = traj.t[mask], traj.x[mask]
    try:
        sol = solve_ivp(
            lambda _t, s: evaluate_rhs(s, coefficients, feature_keys),
            (float(t[0]), float(t[-1])), x[0], t_eval=t,
            method="DOP853", rtol=1e-9, atol=1e-11,
        )
        if sol.success and sol.y.shape[1] == len(t) and np.all(np.isfinite(sol.y)):
            return t, sol.y.T
    except Exception:
        pass
    return t, None


def run_experiment(cfg: ExperimentConfig) -> ExperimentResult:
    """Run one experiment under the fixed benchmark protocol."""
    if cfg.system not in SETUP:
        raise ValueError(f"Unknown system {cfg.system!r}")
    if cfg.window % 2 == 0 or cfg.window <= POLYORDER:
        raise ValueError("Window length must be odd and larger than the polynomial order 3")
    started = time.perf_counter()
    t_end, dt, train_ic, test_ic = SETUP[cfg.system]
    system = get_system(cfg.system)
    t = np.arange(0.0, t_end, dt)
    clean_train = list(simulate_ensemble(system, t, [np.array(x, float) for x in train_ic]))
    test = list(simulate_ensemble(system, t, [np.array(x, float) for x in test_ic]))
    truth = system.ground_truth()

    rng = np.random.default_rng(cfg.seed)
    noisy = [add_measurement_noise(tr, relative_noise=cfg.noise, rng=rng) for tr in clean_train]

    sindy_cfg = SINDyConfig(
        threshold=cfg.threshold,
        differentiation=DifferentiationConfig(window_length=cfg.window),
    )
    disc = SINDyDiscovery(sindy_cfg)
    prep = disc.prepare(noisy)
    res = disc.fit_prepared(prep)
    boot = BootstrapStabilityEngine(
        disc, BootstrapConfig(n_resamples=cfg.n_boot, random_state=cfg.seed)
    ).run(prep)
    freq = stability_scores(boot)

    true_dense = truth.to_dense(prep.state_names, prep.feature_keys)
    true_mask = np.abs(true_dense) > 1e-8
    sup = equation_recovery_f1(res, truth)
    horizon = t_end * 0.25 if cfg.system == "lorenz" else t_end
    roll = rollout_rmse(res, test, horizon=horizon)
    rollouts = [_rollout(res.coefficients, res.feature_keys, tr, horizon) for tr in test]

    metrics = {
        "support_f1": float(sup.f1),
        "precision": float(sup.precision),
        "recall": float(sup.recall),
        "true_positives": sup.true_positives,
        "false_positives": sup.false_positives,
        "false_negatives": sup.false_negatives,
        "coef_error": float(coefficient_relative_error(res, truth)),
        "rollout_nrmse": float(roll.normalized_rmse),
        "failed_rollouts": roll.failed_rollouts,
        "stability_true_terms": float(freq[true_mask].mean()),
        "stability_false_terms": float(freq[~true_mask].mean()),
        "complexity": int(res.complexity),
        "n_true_terms": int(true_mask.sum()),
    }
    return ExperimentResult(
        config=cfg, state_names=prep.state_names, feature_names=prep.feature_names,
        t=t, clean_train=clean_train, noisy_train=noisy, test=test, rollouts=rollouts,
        horizon=horizon, coefficients=res.coefficients, true_coefficients=true_dense,
        support=res.support, selection_frequency=freq,
        ci_lower=boot.coefficient_ci_lower, ci_upper=boot.coefficient_ci_upper,
        metrics=metrics, status=classify_status(sup.f1),
        elapsed_s=time.perf_counter() - started,
    )


def format_equations(state_names, feature_names, coefficients, tol=1e-12) -> list[str]:
    """Readable equations such as ``d(prey)/dt = 1.1 prey - 0.4 prey*predator``."""
    lines = []
    for i, name in enumerate(state_names):
        terms = []
        for j, feat in enumerate(feature_names):
            c = float(coefficients[i, j])
            if abs(c) <= tol:
                continue
            monomial = feat.replace(" ", "*")
            sign = "-" if c < 0 else "+"
            terms.append((sign, f"{abs(c):.4g} {monomial}"))
        if not terms:
            rhs = "0"
        else:
            first_sign, first = terms[0]
            rhs = ("-" if first_sign == "-" else "") + first
            for sign, body in terms[1:]:
                rhs += f" {sign} {body}"
        lines.append(f"d({name})/dt = {rhs}")
    return lines


def config_to_dict(cfg: ExperimentConfig) -> dict:
    return asdict(cfg)
