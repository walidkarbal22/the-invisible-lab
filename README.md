# THE INVISIBLE

A reproducible benchmark for equation discovery from noisy trajectories, with bootstrap stability analysis.

The CORE release implements sparse identification of nonlinear dynamics (SINDy) on five systems with known ground truth, and measures how reliably the discovered terms are recovered as measurement noise increases.

## Contents
- `src/the_invisible/systems`: five dynamical systems and their true coefficients
- `src/the_invisible/data`: simulation and noise corruption
- `src/the_invisible/discovery`: polynomial library, Savitzky-Golay differentiation, STLSQ
- `src/the_invisible/reliability`: trajectory bootstrap with moving-block fallback
- `src/the_invisible/metrics`: support F1, coefficient error, rollout error, stability
- `src/the_invisible/experiments`: single-experiment runner shared by the benchmark and the app
- `app/`: THE INVISIBLE STUDIO, an interactive Streamlit application
- `scripts/run_benchmark.py`: full benchmark
- `docs/`: methodology and protocol

## Installation
```
pip install -e .
pytest
PYTHONPATH=src python scripts/run_benchmark.py
```

## THE INVISIBLE STUDIO

An interactive experiment environment built on the CORE package. A user chooses a synthetic system, the measurement noise, the Savitzky-Golay window, the STLSQ threshold, the number of bootstrap resamples and the seed, then runs one experiment. Results are computed live by the same code as the benchmark script. Nothing in the interface is simulated for display.

```
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

| Tab | Content |
|---|---|
| Overview | Status derived from support F1, key metrics, run provenance, JSON export |
| Data | Clean and noisy training trajectories, realized noise level |
| Discovery | Ground-truth and discovered equations, coefficient table |
| Reliability | Bootstrap selection-frequency heatmap, 95 percent bootstrap intervals |
| Rollout | Held-out trajectories: true versus discovered model |
| Benchmark | Stored benchmark results read from `experiments/results/benchmark.csv` |
| Limitations | Identifiability, noise sensitivity, scope |

The status label is descriptive: support F1 of 1.0 is exact support recovery, 0.5 to below 1.0 is partial recovery, below 0.5 is failed recovery. Selection frequencies are empirical stability under resampling and are not calibrated probabilities. The training and held-out initial conditions, the polynomial library and the optimizer are fixed so that interactive runs stay comparable with the stored benchmark; `tests/test_runner.py` checks that the runner reproduces a stored benchmark row.

![Overview, Lotka-Volterra at 5 percent noise](docs/images/01_overview.svg)
![Discovered versus true equations](docs/images/03_discovery.svg)
![Bootstrap selection frequency, Lotka-Volterra](docs/images/04_reliability.svg)
![Held-out rollout](docs/images/05_rollout.svg)
![Lorenz at 5 percent noise: recovery failed, reported as such](docs/images/08_lorenz_overview.svg)
![Bootstrap selection frequency, Lorenz at 5 percent noise](docs/images/09_lorenz_reliability.svg)

## Results
Measured with seed 42, 200 bootstrap resamples, six training trajectories and two held-out initial conditions per system. Sampling intervals are 0.02 (damped oscillator), 0.01 (Lotka-Volterra, Duffing), 0.002 (Lorenz) and 0.05 (SIR). Coefficient error is the Frobenius norm of the difference between discovered and true coefficient matrices divided by the Frobenius norm of the true matrix. Rollout error is normalized RMSE on the held-out initial conditions. Stability columns give the mean bootstrap selection frequency over true terms and over false terms.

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
- SIR is not recovered. The three-state formulation is collinear because S + I + R is conserved. This is reported as an identifiability limitation, not as a successful recovery. See `docs/methodology.md`.
- Stability scores separate true from false terms on the well-recovered systems. They are selection frequencies from six training trajectories and should be read as preliminary empirical stability. They are not calibrated probabilities that a term is correct.
- All results are conditional on the stated systems, noise model, library and parameters. They are an initial controlled evaluation and do not show robustness on arbitrary systems.

## Planned work
- Conservation-aware two-state SIR formulation compared against the three-state benchmark.
- Lorenz sensitivity study over differentiation window, threshold and exact derivative error.
- More initial conditions and independent random seeds for the stability analysis.

## Limitations
See `docs/methodology.md`.

## License
MIT
