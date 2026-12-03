"""Trajectory container with validation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..systems.base import FloatArray


@dataclass(frozen=True)
class Trajectory:
    """An observed multivariate time series on a time grid.

    Attributes
    ----------
    t:
        Strictly increasing time stamps, shape ``(n_samples,)``.
    x:
        State observations, shape ``(n_samples, n_states)``.
    state_names:
        Names of the state variables, in column order.
    trajectory_id:
        Identifier used for bootstrap grouping and reporting.
    """

    t: FloatArray
    x: FloatArray
    state_names: tuple[str, ...]
    trajectory_id: str

    def __post_init__(self) -> None:
        if self.t.ndim != 1:
            raise ValueError("t must be one-dimensional")
        if self.x.ndim != 2:
            raise ValueError("x must have shape (n_samples, n_states)")
        if self.x.shape[0] != self.t.size:
            raise ValueError("Time and observation lengths differ")
        if self.x.shape[1] != len(self.state_names):
            raise ValueError("State dimension mismatch")
        if not np.all(np.diff(self.t) > 0):
            raise ValueError("Time must be strictly increasing")
        if not np.all(np.isfinite(self.x)):
            raise ValueError("Trajectory contains non-finite values")

    @property
    def n_samples(self) -> int:
        return int(self.t.size)

    @property
    def n_states(self) -> int:
        return int(self.x.shape[1])
