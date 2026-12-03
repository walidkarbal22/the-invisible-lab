# Benchmark protocol

Command: `PYTHONPATH=src python scripts/run_benchmark.py`

Defaults: noise levels 0, 1, 5 and 10 percent; 200 bootstrap resamples; seed 42; STLSQ threshold 0.05; Savitzky-Golay window 11.

Each system uses six training trajectories and two held-out initial conditions for rollout. Results are written to `experiments/results/benchmark.csv` and `benchmark.md`. Rows are deterministic for a fixed seed on the same library versions.
