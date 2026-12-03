"""SINDy discovery engine.

Sparse regression with PySINDy's STLSQ optimizer over the polynomial
feature library. The regression problem is normalized before
thresholding: candidate features such as x, x**2 and x**3 can have very
different magnitudes, so a single threshold on unscaled coefficients
would select features inconsistently.

With feature RMS scales s_j and target RMS scales r_k, STLSQ fits

    (X_dot / r) = (Theta / s) @ B

and physical coefficients are recovered as Xi_kj = B_kj * r_k / s_j.
The STLSQ threshold therefore acts on normalized coefficients.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from pysindy.optimizers import STLSQ

from ..data.trajectory import Trajectory
from ..systems.base import FeatureKey, FloatArray
from .differentiation import DifferentiationConfig, differentiate
from .features import PolynomialFeatureLibrary

_SUPPORT_TOL = 1e-12


@dataclass(frozen=True)
class SINDyConfig:
    polynomial_degree: int = 3
    include_bias: bool = False
    threshold: float = 0.05
    alpha: float = 1e-6
    max_iter: int = 100
    differentiation: DifferentiationConfig = field(default_factory=DifferentiationConfig)


@dataclass(frozen=True)
class ScalingStats:
    """Reference RMS scales computed once on the training dataset."""

    feature_rms: FloatArray
    target_rms: FloatArray


@dataclass(frozen=True)
class PreparedTrajectory:
    trajectory_id: str
    t: FloatArray
    theta: FloatArray
    x_dot: FloatArray


@dataclass(frozen=True)
class PreparedDataset:
    trajectories: tuple[PreparedTrajectory, ...]
    state_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    feature_keys: tuple[FeatureKey, ...]
    scaling: ScalingStats


@dataclass
class DiscoveryResult:
    """Output of one discovery run.

    ``coefficients`` has shape ``(n_states, n_features)``; row k holds
    the physical coefficients of the equation for state k. ``support``
    marks coefficients whose normalized magnitude is nonzero.
    """

    coefficients: FloatArray
    normalized_coefficients: FloatArray
    support: NDArray[np.bool_]
    state_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    feature_keys: tuple[FeatureKey, ...]
    threshold: float
    complexity: int


def _rms(columns: FloatArray) -> FloatArray:
    scale = np.sqrt(np.mean(columns**2, axis=0))
    return np.where(scale == 0.0, 1.0, scale)


class SINDyDiscovery:
    """Equation discovery with explicit control of preprocessing."""

    def __init__(self, config: SINDyConfig | None = None) -> None:
        self.config = config or SINDyConfig()

    def prepare(self, trajectories: list[Trajectory]) -> PreparedDataset:
        """Differentiate trajectories and build regression matrices.

        Derivatives are estimated separately for each trajectory on its
        original continuous time grid. Trajectories are concatenated only
        to compute the global reference scales, which are stored and kept
        fixed for every later fit (including bootstrap resamples).
        """
        if not trajectories:
            raise ValueError("At least one trajectory is required")
        library = PolynomialFeatureLibrary(
            degree=self.config.polynomial_degree,
            include_bias=self.config.include_bias,
        ).fit(trajectories)

        prepared = []
        for traj in trajectories:
            diff = differentiate(traj, self.config.differentiation)
            prepared.append(
                PreparedTrajectory(
                    trajectory_id=traj.trajectory_id,
                    t=diff.t,
                    theta=library.transform(diff.x_smooth),
                    x_dot=diff.x_dot,
                )
            )

        theta_all = np.vstack([p.theta for p in prepared])
        xdot_all = np.vstack([p.x_dot for p in prepared])
        scaling = ScalingStats(feature_rms=_rms(theta_all), target_rms=_rms(xdot_all))

        return PreparedDataset(
            trajectories=tuple(prepared),
            state_names=trajectories[0].state_names,
            feature_names=library.feature_names,
            feature_keys=library.feature_keys,
            scaling=scaling,
        )

    def fit(self, trajectories: list[Trajectory]) -> DiscoveryResult:
        """Prepare and fit in one step."""
        return self.fit_prepared(self.prepare(trajectories))

    def fit_prepared(self, prepared: PreparedDataset) -> DiscoveryResult:
        """Fit on the concatenated prepared matrices."""
        theta = np.vstack([p.theta for p in prepared.trajectories])
        x_dot = np.vstack([p.x_dot for p in prepared.trajectories])
        return self.fit_design_matrix(
            theta,
            x_dot,
            state_names=prepared.state_names,
            feature_names=prepared.feature_names,
            feature_keys=prepared.feature_keys,
            scaling=prepared.scaling,
        )

    def fit_design_matrix(
        self,
        theta: FloatArray,
        x_dot: FloatArray,
        *,
        state_names: tuple[str, ...],
        feature_names: tuple[str, ...],
        feature_keys: tuple[FeatureKey, ...],
        scaling: ScalingStats,
    ) -> DiscoveryResult:
        """Fit STLSQ on a (possibly resampled) design with fixed scaling.

        The bootstrap engine calls this repeatedly with resampled rows;
        scaling is always the reference scaling of the original prepared
        dataset, so a coefficient cannot cross the threshold merely
        because normalization changed between experiments.
        """
        optimizer = STLSQ(
            threshold=self.config.threshold,
            alpha=self.config.alpha,
            max_iter=self.config.max_iter,
            normalize_columns=False,
            unbias=True,
        )
        theta_scaled = theta / scaling.feature_rms
        xdot_scaled = x_dot / scaling.target_rms
        optimizer.fit(theta_scaled, xdot_scaled)

        beta = np.asarray(optimizer.coef_, dtype=float)
        if beta.ndim == 1:
            beta = beta.reshape(1, -1)

        coefficients = beta * scaling.target_rms[:, None] / scaling.feature_rms[None, :]
        support = np.abs(beta) > _SUPPORT_TOL

        return DiscoveryResult(
            coefficients=coefficients,
            normalized_coefficients=beta,
            support=support,
            state_names=state_names,
            feature_names=feature_names,
            feature_keys=feature_keys,
            threshold=self.config.threshold,
            complexity=int(np.count_nonzero(support)),
        )
