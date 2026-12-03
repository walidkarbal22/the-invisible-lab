# Methodology

## Pipeline
1. Simulate trajectories from five known dynamical systems (damped oscillator, Lotka-Volterra, Duffing, Lorenz, SIR) from several initial conditions.
2. Corrupt the states with seeded Gaussian measurement noise, scaled per state by relative noise level.
3. Estimate derivatives with a Savitzky-Golay filter (window 11, polynomial order 3).
4. Build a polynomial feature library up to degree 3 without a bias term.
5. Fit sparse coefficients with sequentially thresholded least squares (SINDy STLSQ, threshold 0.05) using a fixed reference scaling.
6. Resample whole trajectories (200 bootstrap resamples) and refit with the same scaling. A moving-block fallback exists for a single trajectory.
7. Report the selection frequency of every term as a stability score.

## Metrics
- Support F1 against the known true terms.
- Relative coefficient error on the full coefficient matrix.
- Normalized rollout RMSE on initial conditions not used in training.
- Stability: mean bootstrap selection frequency over true terms and over false terms.

## Limitations
- Stability scores are bootstrap selection frequencies. They are not calibrated probabilities that a term is correct.
- Results come from one noise model (Gaussian, relative), one library and one random seed.
- The SIR system is not recovered. Its states sum to a constant, so the polynomial library is collinear and STLSQ cannot identify a unique sparse model. This is reported as measured and is not tuned away.
- At 5 percent noise the Lorenz support recovery degrades sharply with the fixed threshold and window.
- Excluded from this release: PySR, PyMC, neural models and a web API.
