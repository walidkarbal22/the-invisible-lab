"""Lorenz-63 system, the canonical chaotic benchmark.

    dx/dt = sigma * (y - x)
    dy/dt = x * (rho - z) - y
    dz/dt = x * y - beta * z

Ground truth is polynomial of degree two. Chaos makes long-horizon
rollout error grow exponentially even for accurate equation recovery,
so rollout metrics must be interpreted per horizon length.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import FloatArray, GroundTruth


@dataclass(frozen=True)
class LorenzSystem:
    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0

    name = "lorenz"
    state_names = ("x", "y", "z")

    def rhs(self, t: float, state: FloatArray) -> FloatArray:
        x, y, z = state
        return np.array(
            [
                self.sigma * (y - x),
                x * (self.rho - z) - y,
                x * y - self.beta * z,
            ]
        )

    def default_initial_conditions(self) -> FloatArray:
        return np.array([1.0, 1.0, 1.0])

    def ground_truth(self) -> GroundTruth:
        return GroundTruth(
            {
                "x": {(1, 0, 0): -self.sigma, (0, 1, 0): self.sigma},
                "y": {
                    (1, 0, 0): self.rho,
                    (0, 1, 0): -1.0,
                    (1, 0, 1): -1.0,
                },
                "z": {(1, 1, 0): 1.0, (0, 0, 1): -self.beta},
            }
        )
