"""Common interface for benchmark dynamical systems.

Every benchmark system is an autonomous continuous-time model

    dx/dt = f(x; theta),

with exactly known governing equations. Ground truth is expressed as
monomial coefficients keyed by exponent vectors so that discovered
equations can be compared against it without parsing equation strings.

A ``FeatureKey`` is a tuple of non-negative integer exponents, one per
state variable. For state variables ordered as ``(x, y, z)`` the key
``(2, 1, 0)`` denotes the monomial ``x**2 * y``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
FeatureKey = tuple[int, ...]


@dataclass(frozen=True)
class GroundTruth:
    """Exact governing-equation coefficients of a benchmark system.

    ``equations`` maps a state name to a mapping of monomial exponent
    keys to their physical coefficients in that state's equation.
    Monomials not listed have coefficient zero.
    """

    equations: Mapping[str, Mapping[FeatureKey, float]]

    def to_dense(
        self,
        state_names: tuple[str, ...],
        feature_keys: tuple[FeatureKey, ...],
    ) -> FloatArray:
        """Expand to a dense coefficient matrix of shape (n_states, n_features)."""
        key_index = {key: j for j, key in enumerate(feature_keys)}
        matrix = np.zeros((len(state_names), len(feature_keys)))
        for i, name in enumerate(state_names):
            for key, value in self.equations.get(name, {}).items():
                if key in key_index:
                    matrix[i, key_index[key]] = value
        return matrix


class DynamicalSystem(Protocol):
    """Interface every benchmark system must provide."""

    name: str
    state_names: tuple[str, ...]

    def rhs(self, t: float, state: FloatArray) -> FloatArray:
        """Vector field evaluated at time ``t`` and ``state``."""
        ...

    def default_initial_conditions(self) -> FloatArray:
        """A valid default initial state."""
        ...

    def ground_truth(self) -> GroundTruth:
        """Exact monomial coefficients of the governing equations."""
        ...
