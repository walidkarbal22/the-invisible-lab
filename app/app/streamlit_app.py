"""THE INVISIBLE STUDIO: an experiment environment for equation discovery.

Run from the repository root:

    streamlit run app/streamlit_app.py

The app calls the same code as scripts/run_benchmark.py. It runs one
experiment at a time under the fixed benchmark protocol and displays
the measured evidence. Nothing shown here is simulated for display.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from the_invisible import __version__  # noqa: E402
from the_invisible.experiments.runner import (  # noqa: E402
    SETUP,
    ExperimentConfig,
    config_to_dict,
    format_equations,
    run_experiment,
)

BENCHMARK_PATH = ROOT / "experiments" / "results" / "benchmark.csv"
NOISE_LEVELS = [0.0, 0.01, 0.05, 0.10]
SYSTEM_LABELS = {
    "damped_oscillator": "Damped oscillator",
    "lotka_volterra": "Lotka-Volterra",
    "duffing": "Duffing oscillator",
    "lorenz": "Lorenz",
    "sir": "SIR epidemic model",
}
COLORS = {"clean": "#8A94A6", "noisy": "#4FC3F7", "pred": "#FFB74D", "accent": "#4FC3F7"}

st.set_page_config(page_title="THE INVISIBLE STUDIO", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 4rem; max-width: 1280px;}
    .brand {letter-spacing: 0.18em; font-size: 0.8rem; color: #4FC3F7; margin-bottom: 0;}
    .title {font-size: 2.1rem !important; line-height: 1.2; font-weight: 700; margin: 0 0 0.2rem 0;}
    .subtitle {color: #9AA7BC; margin-bottom: 1.2rem;}
    .status {display: inline-block; padding: 0.25rem 0.7rem; border-radius: 4px;
             font-weight: 600; border: 1px solid;}
    .ok {color: #81C784; border-color: #81C784;}
    .part {color: #FFB74D; border-color: #FFB74D;}
    .bad {color: #E57373; border-color: #E57373;}
    .prov {color: #9AA7BC; font-size: 0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(max_entries=16, show_spinner=False)
def cached_experiment(system, noise, window, threshold, n_boot, seed, version):
    # `version` is part of the cache key so a package upgrade invalidates results.
    return run_experiment(ExperimentConfig(system, noise, window, threshold, n_boot, seed))


@st.cache_data(show_spinner=False)
def load_benchmark() -> pd.DataFrame:
    if not BENCHMARK_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(BENCHMARK_PATH)


def layout(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", y=1.08),
    )
    return fig


def status_class(status: str) -> str:
    return {"Exact support recovery": "ok", "Partial recovery": "part"}.get(status, "bad")


# ---------------------------------------------------------------- header
st.markdown('<p class="brand">THE INVISIBLE  |  CORE v' + __version__ + "</p>", unsafe_allow_html=True)
st.markdown('<p class="title">Scientific Discovery Studio</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">An experiment environment for equation discovery from noisy '
    "trajectories, with bootstrap stability analysis. All systems are synthetic and have "
    "known ground truth.</p>",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Experiment")
    with st.form("experiment_config"):
        system = st.selectbox(
            "System", list(SETUP), index=1, format_func=lambda k: SYSTEM_LABELS[k], key="w_system"
        )
        noise = st.select_slider(
            "Relative measurement noise", options=NOISE_LEVELS, value=0.05,
            format_func=lambda v: f"{int(v * 100)}%", key="w_noise",
        )
        window = st.select_slider(
            "Savitzky-Golay window (samples)", options=[5, 7, 9, 11, 15, 21, 31, 51], value=11, key="w_window"
        )
        threshold = st.number_input(
            "STLSQ threshold (normalized)", min_value=0.001, max_value=0.5, value=0.05,
            step=0.005, format="%.3f", key="w_threshold",
        )
        n_boot = st.selectbox("Bootstrap resamples", [50, 100, 200, 500], index=2, key="w_boot")
        seed = st.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=42, step=1, key="w_seed")
        submitted = st.form_submit_button("Run experiment", type="primary", width="stretch")
    st.caption(
        "Fixed protocol: 6 training trajectories, 2 held-out initial conditions, polynomial "
        "library of degree 3, Savitzky-Golay polynomial order 3, trajectory bootstrap."
    )

if submitted:
    try:
        with st.spinner("Running experiment"):
            st.session_state["result"] = cached_experiment(
                system, float(noise), int(window), float(threshold), int(n_boot), int(seed), __version__
            )
        st.session_state.pop("error", None)
    except Exception as exc:  # shown to the user, not swallowed
        st.session_state["error"] = f"{type(exc).__name__}: {exc}"

tab_names = ["Overview", "Data", "Discovery", "Reliability", "Rollout", "Benchmark", "Limitations"]
tabs = st.tabs(tab_names)
result = st.session_state.get("result")

# ------------------------------------------------------------- overview
with tabs[0]:
    if "error" in st.session_state:
        st.error(st.session_state["error"])
    if result is None:
        st.info("Choose a configuration in the sidebar and press Run experiment. Results are computed live from the CORE package.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Systems", len(SETUP))
        c2.metric("Default bootstrap resamples", 200)
        c3.metric("Noise conditions", len(NOISE_LEVELS))
    else:
        cfg, m = result.config, result.metrics
        st.markdown(
            f'<span class="status {status_class(result.status)}">{result.status}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p class="prov">{SYSTEM_LABELS[cfg.system]} | noise {cfg.noise:.0%} | window {cfg.window} | '
            f"threshold {cfg.threshold} | {cfg.n_boot} resamples | seed {cfg.seed} | "
            f"CORE v{result.version} | computed in {result.elapsed_s:.1f} s</p>",
            unsafe_allow_html=True,
        )
        c = st.columns(5)
        c[0].metric("Support F1", f"{m['support_f1']:.3f}")
        c[1].metric("Coefficient error", f"{m['coef_error']:.4f}")
        c[2].metric("Rollout NRMSE", "n/a" if np.isnan(m["rollout_nrmse"]) else f"{m['rollout_nrmse']:.4f}")
        c[3].metric("Stability, true terms", f"{m['stability_true_terms']:.3f}")
        c[4].metric("Stability, false terms", f"{m['stability_false_terms']:.3f}")
        st.caption(
            "Status is derived from support F1 only: 1.0 is exact support recovery, 0.5 to below 1.0 is partial, "
            "below 0.5 is failed. Selection frequencies are empirical stability under resampling, not calibrated probabilities."
        )
        export = {
            "package_version": result.version,
            "configuration": config_to_dict(cfg),
            "status": result.status,
            "metrics": m,
            "state_names": list(result.state_names),
            "feature_names": list(result.feature_names),
            "discovered_coefficients": result.coefficients.tolist(),
            "true_coefficients": result.true_coefficients.tolist(),
            "selection_frequency": result.selection_frequency.tolist(),
            "coefficient_ci_95_lower": result.ci_lower.tolist(),
            "coefficient_ci_95_upper": result.ci_upper.tolist(),
        }
        st.download_button(
            "Download result as JSON", json.dumps(export, indent=2),
            file_name=f"invisible_{cfg.system}_noise{cfg.noise}_seed{cfg.seed}.json",
            mime="application/json",
        )

# ----------------------------------------------------------------- data
with tabs[1]:
    if result is None:
        st.info("Run an experiment to see its data.")
    else:
        st.markdown(
            "The clean trajectory is simulator ground truth and would not be available to a researcher "
            "with real measurements. The discovery engine only sees the noisy observations."
        )
        k = st.number_input("Training trajectory", 1, len(result.noisy_train), 1, key="data_traj") - 1
        clean, noisy = result.clean_train[k], result.noisy_train[k]
        n = len(result.state_names)
        fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.06)
        step = max(1, len(clean.t) // 600)
        for i, name in enumerate(result.state_names):
            fig.add_trace(go.Scatter(x=clean.t, y=clean.x[:, i], mode="lines", name="clean",
                                     line=dict(color=COLORS["clean"], width=1.5), showlegend=i == 0), row=i + 1, col=1)
            fig.add_trace(go.Scatter(x=noisy.t[::step], y=noisy.x[::step, i], mode="markers", name="noisy",
                                     marker=dict(color=COLORS["noisy"], size=3), showlegend=i == 0), row=i + 1, col=1)
            fig.update_yaxes(title_text=name, row=i + 1, col=1)
        fig.update_xaxes(title_text="time", row=n, col=1)
        st.plotly_chart(layout(fig, 220 * n + 80), width="stretch")
        resid = noisy.x - clean.x
        st.dataframe(
            pd.DataFrame({
                "state": result.state_names,
                "clean std": clean.x.std(axis=0, ddof=1),
                "noise std (realized)": resid.std(axis=0, ddof=1),
                "realized / clean": resid.std(axis=0, ddof=1) / clean.x.std(axis=0, ddof=1),
            }).round(5),
            hide_index=True,
        )
        st.caption(f"{clean.n_samples} time points per trajectory, {len(result.noisy_train)} training and {len(result.test)} held-out trajectories. Plotted points are thinned for display only.")

# ------------------------------------------------------------ discovery
with tabs[2]:
    if result is None:
        st.info("Run an experiment to see discovered equations.")
    else:
        left, right = st.columns(2)
        with left:
            st.subheader("Ground truth")
            for line in format_equations(result.state_names, result.feature_names, result.true_coefficients):
                st.code(line, language=None, wrap_lines=True)
        with right:
            st.subheader("Discovered")
            for line in format_equations(result.state_names, result.feature_names, result.coefficients):
                st.code(line, language=None, wrap_lines=True)
        m = result.metrics
        st.markdown(
            f"True terms recovered: **{m['true_positives']} of {m['n_true_terms']}**. "
            f"Spurious terms: **{m['false_positives']}**. Missed terms: **{m['false_negatives']}**."
        )
        rows = []
        for i, s in enumerate(result.state_names):
            for j, f in enumerate(result.feature_names):
                t_c, d_c = result.true_coefficients[i, j], result.coefficients[i, j]
                if abs(t_c) > 1e-8 or result.support[i, j]:
                    rows.append({
                        "equation": f"d({s})/dt", "term": f,
                        "true": round(float(t_c), 5), "discovered": round(float(d_c), 5),
                        "selected": bool(result.support[i, j]),
                        "in ground truth": abs(t_c) > 1e-8,
                    })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ---------------------------------------------------------- reliability
with tabs[3]:
    if result is None:
        st.info("Run an experiment to see bootstrap stability.")
    else:
        st.markdown(
            "Selection frequency is the fraction of bootstrap resamples in which a term is selected. "
            "It describes stability under a defined resampling procedure. It is not a calibrated "
            "probability that the term is correct."
        )
        truth_mask = np.abs(result.true_coefficients) > 1e-8
        hover = [[f"{result.state_names[i]}: {result.feature_names[j]}<br>frequency {result.selection_frequency[i, j]:.3f}"
                  f"<br>{'in ground truth' if truth_mask[i, j] else 'not in ground truth'}"
                  for j in range(len(result.feature_names))] for i in range(len(result.state_names))]
        fig = go.Figure(go.Heatmap(
            z=result.selection_frequency, x=list(result.feature_names),
            y=[f"d({s})/dt" for s in result.state_names], zmin=0, zmax=1,
            colorscale="Viridis", text=hover, hoverinfo="text", colorbar=dict(title="frequency"),
        ))
        for i in range(truth_mask.shape[0]):
            for j in range(truth_mask.shape[1]):
                if truth_mask[i, j]:
                    fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                                  line=dict(color="#FF8A65", width=2))
        fig.update_xaxes(tickangle=-45)
        st.plotly_chart(layout(fig, 140 + 90 * len(result.state_names)), width="stretch")
        st.caption("Orange outlines mark terms that are in the ground-truth equations.")
        st.subheader("95% bootstrap intervals, true terms")
        rows = []
        for i, s in enumerate(result.state_names):
            for j, f in enumerate(result.feature_names):
                if truth_mask[i, j]:
                    rows.append({
                        "equation": f"d({s})/dt", "term": f,
                        "true": round(float(result.true_coefficients[i, j]), 5),
                        "discovered": round(float(result.coefficients[i, j]), 5),
                        "lower 2.5%": round(float(result.ci_lower[i, j]), 5),
                        "upper 97.5%": round(float(result.ci_upper[i, j]), 5),
                        "selection frequency": round(float(result.selection_frequency[i, j]), 3),
                    })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Intervals are percentile intervals over resamples of six training trajectories. They reflect resampling variability, not coverage guarantees.")

# -------------------------------------------------------------- rollout
with tabs[4]:
    if result is None:
        st.info("Run an experiment to see held-out rollouts.")
    else:
        m = result.metrics
        st.markdown(
            "Each held-out initial condition is integrated forward with the discovered equations and compared "
            f"with the true trajectory over a horizon of {result.horizon:g} time units. "
            f"Normalized RMSE: **{'n/a' if np.isnan(m['rollout_nrmse']) else round(m['rollout_nrmse'], 4)}**. "
            f"Failed integrations: **{m['failed_rollouts']} of {len(result.test)}**."
        )
        if result.config.system == "lorenz":
            st.info("Lorenz is chaotic. Small equation errors make long-horizon trajectories diverge, so divergence here is not by itself proof that the discovered structure is wrong. The horizon is limited to one quarter of the simulated span.")
        k = st.radio("Held-out trajectory", list(range(1, len(result.test) + 1)), horizontal=True, key="roll_traj") - 1
        t_true = result.test[k]
        t_pred, x_pred = result.rollouts[k]
        mask = t_true.t <= t_pred[-1] + 1e-12
        if x_pred is None:
            st.error("Integration of the discovered equations failed for this initial condition.")
        n = len(result.state_names)
        fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.06)
        for i, name in enumerate(result.state_names):
            fig.add_trace(go.Scatter(x=t_true.t[mask], y=t_true.x[mask, i], mode="lines", name="true",
                                     line=dict(color=COLORS["clean"], width=2), showlegend=i == 0), row=i + 1, col=1)
            if x_pred is not None:
                fig.add_trace(go.Scatter(x=t_pred, y=x_pred[:, i], mode="lines", name="discovered model",
                                         line=dict(color=COLORS["pred"], width=2, dash="dash"), showlegend=i == 0), row=i + 1, col=1)
            fig.update_yaxes(title_text=name, row=i + 1, col=1)
        fig.update_xaxes(title_text="time", row=n, col=1)
        st.plotly_chart(layout(fig, 220 * n + 80), width="stretch")

# ------------------------------------------------------------ benchmark
with tabs[5]:
    bench = load_benchmark()
    if bench.empty:
        st.warning(f"The published benchmark file was not found at {BENCHMARK_PATH.relative_to(ROOT)}. Run scripts/run_benchmark.py to generate it.")
    else:
        st.markdown(
            "Published CORE benchmark read directly from `experiments/results/benchmark.csv` "
            "(seed 42, 200 resamples). Interactive experiments are separate from these stored results."
        )
        chosen = st.multiselect("Systems", list(SETUP), default=list(SETUP), format_func=lambda k: SYSTEM_LABELS[k])
        view = bench[bench["system"].isin(chosen)]
        metric = st.radio("Metric", ["support_f1", "coef_error", "rollout_nrmse"], horizontal=True)
        fig = go.Figure()
        for s in chosen:
            d = view[view["system"] == s]
            fig.add_trace(go.Scatter(x=d["noise"] * 100, y=d[metric], mode="lines+markers", name=SYSTEM_LABELS[s]))
        fig.update_xaxes(title_text="relative noise (%)")
        fig.update_yaxes(title_text=metric, type="log" if metric != "support_f1" else "linear")
        st.plotly_chart(layout(fig, 400), width="stretch")
        cols = ["system", "noise", "support_f1", "coef_error", "rollout_nrmse", "stability_true_terms", "stability_false_terms"]
        st.dataframe(view[cols], hide_index=True, width="stretch")

# ---------------------------------------------------------- limitations
with tabs[6]:
    st.subheader("Scope and limitations")
    st.markdown(
        """
**SIR: structural non-identifiability.** The three-state SIR model satisfies S + I + R = 1. With a polynomial
library this makes several candidate terms exactly collinear, so coefficients are not identifiable and the
benchmark reports failure for this system. A conservation-aware two-state formulation is planned work.

**Lorenz: noise sensitivity.** In the stored benchmark, support recovery is exact at 0% and 1% noise and degrades at 5% and 10%.
Sensitivity to the differentiation window and threshold has not been studied yet.

**Bootstrap interpretation.** Selection frequencies measure empirical stability under resampling of six training
trajectories. They are not probabilities that a term is correct.

**Synthetic systems.** Every result is for controlled synthetic systems with known equations, additive Gaussian noise
and uniform sampling. Performance on real data has not been established, and recovery metrics need known ground truth.

**Fixed protocol.** The app exposes noise, window, threshold, resamples and seed. Training and held-out initial conditions,
the polynomial library and the optimizer are fixed to keep results comparable with the stored benchmark.
        """
    )
