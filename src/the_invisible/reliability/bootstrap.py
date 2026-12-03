"""Trajectory-aware bootstrap stability engine.

Rows of the prepared regression design (Theta, X_dot) are resampled and
the sparse regression is refit with the reference scaling held fixed.
Derivatives are never recomputed across artificial joins.

Selection frequency is a conditional support-stability statistic under
resampling. It is not a calibrated probability that a term is true.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..discovery.sindy import DiscoveryResult, PreparedDataset, SINDyDiscovery
from ..systems.base import FloatArray


@dataclass(frozen=True)
class BootstrapConfig:
    n_resamples: int = 200
    strategy: Literal["auto", "trajectory", "moving_block"] = "auto"
    block_length: int | None = None
    random_state: int = 42


@dataclass
class BootstrapResult:
    coefficient_samples: FloatArray
    support_samples: NDArray[np.bool_]
    selection_frequency: FloatArray
    coefficient_ci_lower: FloatArray
    coefficient_ci_upper: FloatArray
    feature_names: tuple[str, ...]
    state_names: tuple[str, ...]
    n_resamples: int
    strategy: str


def moving_block_indices(
    n_samples: int, block_length: int, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Non-circular moving-block bootstrap indices."""
    if not 1 <= block_length <= n_samples:
        raise ValueError("Invalid block length")
    n_blocks = int(np.ceil(n_samples / block_length))
    indices: list[int] = []
    for _ in range(n_blocks):
        start = int(rng.integers(0, n_samples - block_length + 1))
        indices.extend(range(start, start + block_length))
    return np.asarray(indices[:n_samples], dtype=np.int64)


class BootstrapStabilityEngine:
    def __init__(self, discovery: SINDyDiscovery, config: BootstrapConfig | None = None):
        self.discovery = discovery
        self.config = config or BootstrapConfig()

    def _trajectory_bootstrap_indices(
        self, n_trajectories: int, rng: np.random.Generator
    ) -> NDArray[np.int64]:
        return rng.integers(0, n_trajectories, size=n_trajectories).astype(np.int64)

    def _moving_block_indices(
        self, n_samples: int, block_length: int, rng: np.random.Generator
    ) -> NDArray[np.int64]:
        return moving_block_indices(n_samples, block_length, rng)

    def _fit_one_resample(
        self, theta: FloatArray, x_dot: FloatArray, prepared: PreparedDataset
    ) -> DiscoveryResult:
        return self.discovery.fit_design_matrix(
            theta,
            x_dot,
            state_names=prepared.state_names,
            feature_names=prepared.feature_names,
            feature_keys=prepared.feature_keys,
            scaling=prepared.scaling,
        )

    def run(self, prepared: PreparedDataset) -> BootstrapResult:
        cfg = self.config
        rng = np.random.default_rng(cfg.random_state)
        strategy = cfg.strategy
        if strategy == "auto":
            strategy = "trajectory" if len(prepared.trajectories) >= 2 else "moving_block"
        if strategy == "moving_block" and len(prepared.trajectories) < 2:
            warnings.warn(
                "Moving-block bootstrap on a single trajectory assumes approximate "
                "stationarity; interpret stability with care.",
                stacklevel=2,
            )

        coefs, supports = [], []
        trajs = prepared.trajectories
        for _ in range(cfg.n_resamples):
            if strategy == "trajectory":
                idx = self._trajectory_bootstrap_indices(len(trajs), rng)
                theta = np.vstack([trajs[i].theta for i in idx])
                x_dot = np.vstack([trajs[i].x_dot for i in idx])
            else:
                thetas, xdots = [], []
                for tr in trajs:
                    n = tr.theta.shape[0]
                    length = cfg.block_length or max(1, int(np.ceil(n ** (1 / 3))))
                    idx = self._moving_block_indices(n, min(length, n), rng)
                    thetas.append(tr.theta[idx])
                    xdots.append(tr.x_dot[idx])
                theta, x_dot = np.vstack(thetas), np.vstack(xdots)
            res = self._fit_one_resample(theta, x_dot, prepared)
            coefs.append(res.coefficients)
            supports.append(res.support)

        coef_arr = np.stack(coefs)
        sup_arr = np.stack(supports)
        return BootstrapResult(
            coefficient_samples=coef_arr,
            support_samples=sup_arr,
            selection_frequency=sup_arr.mean(axis=0),
            coefficient_ci_lower=np.percentile(coef_arr, 2.5, axis=0),
            coefficient_ci_upper=np.percentile(coef_arr, 97.5, axis=0),
            feature_names=prepared.feature_names,
            state_names=prepared.state_names,
            n_resamples=cfg.n_resamples,
            strategy=strategy,
        )
