"""Unforced (autonomous) Duffing oscillator.

    dx/dt = v
    dv/dt = -delta * v - alpha * x - beta * x**3

With alpha < 0 and beta > 0 the potential is a double well, giving
strongly nonlinear dynamics with a cubic term. Keeping the system
autonomous avoids control inputs in the first release; periodic forcing
is postponed to a later version.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import FloatArray, GroundTruth


@dataclass(frozen=True)
class DuffingOscillator:
    delta: float = 0.2
    alpha: float = -1.0
    beta: float = 1.0

    name = "duffing"
    state_names = ("x", "v")

    def rhs(self, t: float, state: FloatArray) -> FloatArray:
        x, v = state
        return np.array(
            [
                v,
                -self.delta * v - self.alpha * x - self.beta * x**3,
            ]
        )

    def default_initial_conditions(self) -> FloatArray:
        return np.array([0.8, 0.0])

    def ground_truth(self) -> GroundTruth:
        return GroundTruth(
            {
                "x": {(0, 1): 1.0},
                "v": {
                    (0, 1): -self.delta,
                    (1, 0): -self.alpha,
                    (3, 0): -self.beta,
                },
            }
        )
