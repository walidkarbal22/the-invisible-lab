"""Damped harmonic oscillator.

    dx/dt = v
    dv/dt = -omega**2 * x - 2 * zeta * omega * v

The vector field is linear, so a polynomial library of degree one
contains the true model exactly. This is the minimal system for
validating equation recovery and noise sensitivity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import FloatArray, GroundTruth


@dataclass(frozen=True)
class DampedOscillator:
    omega: float = 1.5
    zeta: float = 0.15

    name = "damped_oscillator"
    state_names = ("x", "v")

    def rhs(self, t: float, state: FloatArray) -> FloatArray:
        x, v = state
        return np.array(
            [
                v,
                -(self.omega**2) * x - 2.0 * self.zeta * self.omega * v,
            ]
        )

    def default_initial_conditions(self) -> FloatArray:
        return np.array([1.0, 0.0])

    def ground_truth(self) -> GroundTruth:
        return GroundTruth(
            {
                "x": {(0, 1): 1.0},
                "v": {
                    (1, 0): -(self.omega**2),
                    (0, 1): -2.0 * self.zeta * self.omega,
                },
            }
        )
