"""Polynomial candidate-feature library.

SINDy assumes the governing equations can be expressed as

    dX/dt = Theta(X) @ Xi

where Theta(X) collects candidate functions of the state. CORE uses
polynomial monomials through degree three, with no constant (bias)
term: none of the five benchmark systems requires one, and for the SIR
model a constant would be exactly collinear with the conserved state
sum, making coefficients non-identifiable.

Degree three covers every benchmark (linear through cubic) while still
forcing the algorithm to reject unnecessary higher-order terms.
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import PolynomialFeatures

from ..data.trajectory import Trajectory
from ..systems.base import FeatureKey, FloatArray


def evaluate_monomials(x: FloatArray, feature_keys: tuple[FeatureKey, ...]) -> FloatArray:
    """Evaluate monomial features at state samples.

    Parameters
    ----------
    x:
        States, shape ``(n_samples, n_states)`` or ``(n_states,)``.
    feature_keys:
        Monomial exponent keys aligned with the state order.

    Returns
    -------
    Feature matrix of shape ``(n_samples, n_features)``.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    out = np.ones((x.shape[0], len(feature_keys)))
    for j, key in enumerate(feature_keys):
        col = np.ones(x.shape[0])
        for k, power in enumerate(key):
            if power:
                col *= x[:, k] ** power
        out[:, j] = col
    return out


class PolynomialFeatureLibrary:
    """Polynomial monomial library with canonical exponent keys."""

    def __init__(self, degree: int = 3, include_bias: bool = False) -> None:
        if degree < 1:
            raise ValueError("degree must be >= 1")
        self.degree = degree
        self.include_bias = include_bias
        self._transformer: PolynomialFeatures | None = None
        self._feature_keys: tuple[FeatureKey, ...] = ()
        self._feature_names: tuple[str, ...] = ()

    def fit(self, trajectories: list[Trajectory]) -> "PolynomialFeatureLibrary":
        """Fit the library on the state dimension of reference trajectories."""
        if not trajectories:
            raise ValueError("At least one trajectory is required")
        state_names = trajectories[0].state_names
        for traj in trajectories:
            if traj.state_names != state_names:
                raise ValueError("All trajectories must share state names")
        self._transformer = PolynomialFeatures(
            degree=self.degree,
            include_bias=self.include_bias,
        )
        self._transformer.fit(trajectories[0].x)
        self._feature_keys = tuple(
            tuple(int(v) for v in powers) for powers in self._transformer.powers_
        )
        self._feature_names = tuple(
            str(name)
            for name in self._transformer.get_feature_names_out(
                input_features=state_names
            )
        )
        return self

    def transform(self, x: FloatArray) -> FloatArray:
        """Evaluate the library at state samples of shape (n_samples, n_states)."""
        if self._transformer is None:
            raise RuntimeError("Library is not fitted")
        return np.asarray(self._transformer.transform(np.atleast_2d(x)))

    def fit_transform(self, trajectories: list[Trajectory]) -> list[FloatArray]:
        """Fit and transform each trajectory's states."""
        self.fit(trajectories)
        return [self.transform(traj.x) for traj in trajectories]

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    @property
    def feature_keys(self) -> tuple[FeatureKey, ...]:
        return self._feature_keys
