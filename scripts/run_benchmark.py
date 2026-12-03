"""Reproducible CORE benchmark. Writes experiments/results/benchmark.csv and .md."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from the_invisible.data import add_measurement_noise, simulate_ensemble
from the_invisible.discovery import SINDyConfig, SINDyDiscovery
from the_invisible.metrics import (
    coefficient_relative_error,
    equation_recovery_f1,
    rollout_rmse,
    stability_scores,
)
from the_invisible.reliability import BootstrapConfig, BootstrapStabilityEngine
from the_invisible.systems import get_system

SETUP = {
    # name: (t_end, dt, train initial conditions, test initial conditions)
    "damped_oscillator": (20.0, 0.02, [(1, 0), (0.5, 1), (-1, 0.5), (0.8, -0.8), (1.5, 0.2), (-0.5, -1)], [(0.9, 0.3), (-0.7, 0.6)]),
    "lotka_volterra": (20.0, 0.01, [(1.5, 1), (2, 1.2), (1, 0.5), (3, 1), (1.2, 2), (2.5, 0.8)], [(1.8, 1.1), (2.2, 0.9)]),
    "duffing": (20.0, 0.01, [(0.8, 0), (-0.8, 0.2), (1.2, 0), (0.3, 0.5), (-1.5, 0), (0.1, -0.4)], [(1.0, 0.1), (-0.5, 0.3)]),
    "lorenz": (4.0, 0.002, [(1, 1, 1), (-5, -6, 20), (8, 3, 25), (-2, 4, 15), (5, -8, 30), (0, 2, 10)], [(3, -4, 22), (-6, 5, 28)]),
    "sir": (40.0, 0.05, [(0.99, 0.01, 0), (0.95, 0.05, 0), (0.9, 0.1, 0), (0.8, 0.15, 0.05), (0.97, 0.02, 0.01), (0.85, 0.05, 0.1)], [(0.92, 0.06, 0.02), (0.98, 0.02, 0)]),
}


def run(noise_levels, n_boot, seed, threshold, window):
    rows = []
    cfg = SINDyConfig(threshold=threshold)
    cfg = SINDyConfig(threshold=threshold, differentiation=type(cfg.differentiation)(window_length=window))
    for name, (t_end, dt, train_ic, test_ic) in SETUP.items():
        system = get_system(name)
        t = np.arange(0.0, t_end, dt)
        clean_train = simulate_ensemble(system, t, [np.array(x, float) for x in train_ic])
        test = list(simulate_ensemble(system, t, [np.array(x, float) for x in test_ic]))
        truth = system.ground_truth()
        for eta in noise_levels:
            rng = np.random.default_rng(seed)
            train = [add_measurement_noise(tr, relative_noise=eta, rng=rng) for tr in clean_train]
            disc = SINDyDiscovery(cfg)
            prep = disc.prepare(train)
            res = disc.fit_prepared(prep)
            boot = BootstrapStabilityEngine(disc, BootstrapConfig(n_resamples=n_boot, random_state=seed)).run(prep)
            freq = stability_scores(boot)
            true_mask = np.abs(truth.to_dense(prep.state_names, prep.feature_keys)) > 1e-8
            m = equation_recovery_f1(res, truth)
            roll = rollout_rmse(res, test, horizon=t_end * 0.25 if name == "lorenz" else t_end)
            rows.append({
                "system": name, "noise": eta, "support_f1": round(m.f1, 4),
                "coef_error": round(coefficient_relative_error(res, truth), 4),
                "rollout_nrmse": round(roll.normalized_rmse, 4),
                "failed_rollouts": roll.failed_rollouts,
                "stability_true_terms": round(float(freq[true_mask].mean()), 4),
                "stability_false_terms": round(float(freq[~true_mask].mean()), 4),
                "n_boot": n_boot, "threshold": threshold, "window": window, "seed": seed,
            })
            print(rows[-1], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.01, 0.05, 0.10])
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--window", type=int, default=11)
    ap.add_argument("--out", default="experiments/results")
    a = ap.parse_args()
    rows = run(a.noise, a.n_boot, a.seed, a.threshold, a.window)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    cols = ["system", "noise", "support_f1", "coef_error", "rollout_nrmse", "stability_true_terms", "stability_false_terms"]
    with open(out / "benchmark.md", "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")


if __name__ == "__main__":
    main()
