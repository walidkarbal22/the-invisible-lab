# THE INVISIBLE

A reproducible benchmark for equation discovery from noisy trajectories, with bootstrap stability analysis.

The CORE release implements sparse identification of nonlinear dynamics (SINDy) on five systems with known ground truth, and measures how reliably the discovered terms are recovered as measurement noise increases.

## Contents
- `src/the_invisible/systems`: five dynamical systems and their true coefficients
- `src/the_invisible/data`: simulation and noise corruption
- `src/the_invisible/discovery`: polynomial library, Savitzky-Golay differentiation, STLSQ
- `src/the_invisible/reliability`: trajectory bootstrap with moving-block fallback
- `src/the_invisible/metrics`: support F1, coefficient error, rollout error, stability
- `scripts/run_benchmark.py`: full benchmark
- `docs/`: methodology and protocol

## Installation
```
pip install -e .
pytest
PYTHONPATH=src python scripts/run_benchmark.py
```

## Results
Measured with seed 42 and 200 bootstrap resamples. Rollout error is normalized RMSE on held-out initial conditions.

| system | noise | support_f1 | coef_error | rollout_nrmse | stability_true_terms | stability_false_terms |
|---|---|---|---|---|---|---|
| damped_oscillator | 0.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| damped_oscillator | 0.01 | 1.0 | 0.001 | 0.0025 | 1.0 | 0.0 |
| damped_oscillator | 0.05 | 1.0 | 0.0056 | 0.0147 | 1.0 | 0.0 |
| damped_oscillator | 0.1 | 1.0 | 0.0124 | 0.0353 | 1.0 | 0.0 |
| lotka_volterra | 0.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| lotka_volterra | 0.01 | 1.0 | 0.0005 | 0.0004 | 1.0 | 0.0 |
| lotka_volterra | 0.05 | 1.0 | 0.0033 | 0.0059 | 1.0 | 0.0054 |
| lotka_volterra | 0.1 | 1.0 | 0.0092 | 0.0248 | 1.0 | 0.0236 |
| duffing | 0.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| duffing | 0.01 | 1.0 | 0.0001 | 0.0001 | 1.0 | 0.0011 |
| duffing | 0.05 | 1.0 | 0.0008 | 0.0007 | 1.0 | 0.0029 |
| duffing | 0.1 | 1.0 | 0.0032 | 0.0048 | 0.9975 | 0.0046 |
| lorenz | 0.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| lorenz | 0.01 | 1.0 | 0.0012 | 0.001 | 1.0 | 0.0746 |
| lorenz | 0.05 | 0.2609 | 0.1349 | 0.0472 | 0.9357 | 0.7702 |
| lorenz | 0.1 | 0.2295 | 0.3068 | 0.0818 | 0.96 | 0.8755 |
| sir | 0.0 | 0.2857 | 1.2717 | 0.0 | 0.75 | 0.2642 |
| sir | 0.01 | 0.1311 | 3081.0423 | 0.4534 | 0.9988 | 0.9962 |
| sir | 0.05 | 0.1311 | 628.0576 | 0.6237 | 1.0 | 0.9991 |
| sir | 0.1 | 0.1333 | 323.1362 | 0.5996 | 1.0 | 0.9972 |

## Findings
- The damped oscillator, Lotka-Volterra and Duffing systems are recovered exactly in support at every tested noise level.
- Lorenz is recovered at 0 and 1 percent noise and degrades at 5 and 10 percent.
- SIR is not recovered. Conservation of the total population makes the library collinear. See `docs/methodology.md`.
- Stability scores separate true from false terms on the well-recovered systems, but they are selection frequencies and not calibrated probabilities.

## Limitations
See `docs/methodology.md`.

## License
MIT
