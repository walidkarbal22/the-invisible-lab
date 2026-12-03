"""Numerical simulation of benchmark systems.

Simulation produces the clean mathematical truth. The discovery engine
must never receive these ground-truth trajectories directly during
fitting; corruption is applied separately so the same system can be
reproduced under multiple noise conditions.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from ..systems.base import DynamicalSystem, FloatArray
from .trajectory import Trajectory


def simulate_trajectory(
    system: DynamicalSystem,
    t_eval: FloatArray,
    initial_state: FloatArray,
    *,
    method: str = "DOP853",
    rtol: float = 1e-10,
    atol: float = 1e-12,
    trajectory_id: str = "trajectory_0",
) -> Trajectory:
    """Integrate a system and sample it on the given time grid."""
    t_eval = np.asarray(t_eval, dtype=float)
    initial_state = np.asarray(initial_state, dtype=float)

    if t_eval.ndim != 1 or t_eval.size < 3:
        raise ValueError("Invalid time grid")
    if initial_state.shape != (len(system.state_names),):
        raise ValueError("Initial state dimension mismatch")

    solution = solve_ivp(
        fun=system.rhs,
        t_span=(float(t_eval[0]), float(t_eval[-1])),
        y0=initial_state,
        t_eval=t_eval,
        method=method,
        rtol=rtol,
        atol=atol,
    )
    if not solution.success:
        raise RuntimeError(f"Integration failed for {system.name}: {solution.message}")

    return Trajectory(
        t=solution.t,
        x=solution.y.T,
        state_names=system.state_names,
        trajectory_id=trajectory_id,
    )


def simulate_ensemble(
    system: DynamicalSystem,
    t_eval: FloatArray,
    initial_conditions: list[FloatArray],
    *,
    method: str = "DOP853",
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> tuple[Trajectory, ...]:
    """Simulate one trajectory per initial condition."""
    return tuple(
        simulate_trajectory(
            system,
            t_eval,
            ic,
            method=method,
            rtol=rtol,
            atol=atol,
            trajectory_id=f"{system.name}_traj_{k:02d}",
        )
        for k, ic in enumerate(initial_conditions)
    )
