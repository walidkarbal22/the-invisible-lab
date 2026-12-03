"""Rollout RMSE of discovered equations on held-out trajectories.

Chaotic systems can show large long-horizon RMSE even for accurate
equations; report short and long horizons separately.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from ..data.trajectory import Trajectory
from ..discovery.features import evaluate_monomials
from ..discovery.sindy import DiscoveryResult
from ..systems.base import FeatureKey, FloatArray


def evaluate_rhs(
    state: FloatArray, coefficients: FloatArray, feature_keys: tuple[FeatureKey, ...]
) -> FloatArray:
    theta = evaluate_monomials(state, feature_keys)
    return (theta @ coefficients.T).ravel()


@dataclass(frozen=True)
class RolloutMetrics:
    rmse: float
    normalized_rmse: float
    failed_rollouts: int
    n_trajectories: int
    horizon: float


def rollout_rmse(
    discovered: DiscoveryResult,
    test_trajectories: list[Trajectory],
    *,
    horizon: float,
    method: str = "DOP853",
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> RolloutMetrics:
    sq_errs, norms, failed = [], [], 0
    for traj in test_trajectories:
        mask = traj.t <= traj.t[0] + horizon
        t, x = traj.t[mask], traj.x[mask]
        try:
            sol = solve_ivp(
                lambda _t, s: evaluate_rhs(s, discovered.coefficients, discovered.feature_keys),
                (float(t[0]), float(t[-1])),
                x[0],
                t_eval=t,
                method=method,
                rtol=rtol,
                atol=atol,
            )
            if not sol.success or sol.y.shape[1] != len(t) or not np.all(np.isfinite(sol.y)):
                failed += 1
                continue
        except Exception:
            failed += 1
            continue
        err = sol.y.T - x
        sq_errs.append(np.mean(err**2))
        norms.append(np.mean(x**2))
    if not sq_errs:
        return RolloutMetrics(float("nan"), float("nan"), failed, len(test_trajectories), horizon)
    rmse = float(np.sqrt(np.mean(sq_errs)))
    nrmse = float(np.sqrt(np.mean(sq_errs) / np.mean(norms)))
    return RolloutMetrics(rmse, nrmse, failed, len(test_trajectories), horizon)
