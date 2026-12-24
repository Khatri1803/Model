"""Ooty Hacks 2026 - Mission 01: The Fireline.  Round 2 interactive dashboard.

    streamlit run app.py

Fully offline: uses only the local data folder, numpy/pandas/scikit-learn,
matplotlib and Streamlit's built-in charts. All physics, prediction and dispatch
logic is imported from simulator.py / predictor.py / optimizer.py, so the dashboard
shows exactly what run_mission.py computes.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_pipeline import load_and_clean  # noqa: E402
from optimizer import (DEFAULT_IGNITION, DEFAULT_SEED, baseline_strategy,  # noqa: E402
                       compute_improvement, evaluate_over_seeds, make_fleet,
                       optimized_strategy)
from predictor import top_risk_cells, train_and_predict  # noqa: E402
from simulator import (BURNED, BURNING, CONTAINED, UNBURNED,  # noqa: E402
                       SimParams, WildfireSimulator)

# ---- colours ---------------------------------------------------------------
WET = 4  # display-only class: cells the simulator marks CONTAINED at t=0 (too wet to burn)
STATE_COLORS = {UNBURNED: "#cfe3c4", BURNING: "#f47230", BURNED: "#3a3a3a", CONTAINED: "#257de0",
                WET: "#9aa6b2"}
STATE_LABELS = {UNBURNED: "Unburned", BURNING: "Burning", BURNED: "Burned",
                CONTAINED: "Contained (crew)", WET: "Too wet to burn"}
STATE_CMAP = ListedColormap([STATE_COLORS[k] for k in range(5)])
SERIES = {"Baseline": "#257de0", "Optimized": "#f47230"}   # categorical slots 1, 2
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
FIELDS_NEEDED = ("elevation", "vegetation_density", "moisture", "wind_speed", "wind_direction")
FIELD_DEFAULTS = {"elevation": 0.0, "vegetation_density": 0.5, "moisture": 0.3,
                  "wind_speed": 0.0, "wind_direction": 0.0}

st.set_page_config(page_title="The Fireline - Mission 01", page_icon="🔥", layout="wide")


# ---------------------------------------------------------------------------
# Cached computation
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading and cleaning data ...")
def load_data(folder: str):
    arrays, dq = load_and_clean(folder)
    shape = next(iter(arrays.values())).shape
    for k in FIELDS_NEEDED:
        if k not in arrays:
            arrays[k] = np.full(shape, FIELD_DEFAULTS[k])
            dq["warnings"].append(f"Field '{k}' missing; filled with neutral default {FIELD_DEFAULTS[k]}.")
    return arrays, dq


@st.cache_data(show_spinner="Training Random Forest ...")
def load_risk(folder: str):
    arrays, _ = load_data(folder)
    return train_and_predict(arrays)


def wind_defaults(arrays: dict) -> tuple[float, int]:
    speed = round(float(np.mean(arrays["wind_speed"])) * 2) / 2
    rad = np.radians(arrays["wind_direction"])
    mean_dir = np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360
    return speed, int(round(mean_dir / 5) * 5) % 360


def scenario_arrays(folder: str, wind_speed: float, wind_dir: int) -> dict:
    """Dataset arrays with the wind field rescaled/rotated to the sidebar values.
    At the default slider values the data is used unchanged (matches run_mission.py)."""
    arrays, _ = load_data(folder)
    d_speed, d_dir = wind_defaults(arrays)
    out = dict(arrays)
    if wind_speed != d_speed:
        mean = float(np.mean(arrays["wind_speed"]))
        out["wind_speed"] = (arrays["wind_speed"] * (wind_speed / mean) if mean > 0
                             else np.full_like(arrays["wind_speed"], wind_speed))
    if wind_dir != d_dir:
        out["wind_direction"] = (arrays["wind_direction"] + (wind_dir - d_dir)) % 360
    return out


def resolve_ignition(data: dict, r: int, c: int):
    sim = WildfireSimulator(data, seed=0)
    if sim.ignite(r, c):
        return (r, c), None
    alt = sim.nearest_ignitable_cell(r, c)
    return alt, (None if alt is None else
                 f"Cell ({r}, {c}) is too wet to ignite; using nearest ignitable cell {alt}.")


@st.cache_data(show_spinner="Simulating ...", max_entries=64)
def simulate(folder: str, strategy: str, seed: int, ign: tuple, n_units: int,
             wind_speed: float, wind_dir: int, max_ticks: int):
    """Run one scenario and record every tick: states, unit positions and targets."""
    data = scenario_arrays(folder, wind_speed, wind_dir)
    risk_map, _ = load_risk(folder)
    ignition, note = resolve_ignition(data, *ign)
    if ignition is None:
        return None
    frames, units_log = [], []

    def record(sim, units):
        frames.append(sim.state.copy())
        units_log.append([(u.r, u.c, u.target) for u in units])

    if strategy == "No suppression":
        sim = WildfireSimulator(data, seed=seed)
        sim.ignite(*ignition)
        record(sim, [])
        while sim.tick < max_ticks and (sim.state == BURNING).any():
            sim.step()
            record(sim, [])
        metrics = sim.get_metrics()
        metrics.update(total_unit_travel_distance_km=0.0, total_resources_used=0)
    else:
        fn = baseline_strategy if strategy == "Baseline" else optimized_strategy
        fleet = make_fleet(data["elevation"].shape, n_units=n_units)
        metrics = fn(data, risk_map, seed=seed, ignition=ignition, max_ticks=max_ticks,
                     fleet=fleet, on_tick=record)
    frames = np.array(frames, dtype=np.int8)
    return {"frames": frames, "units": units_log, "wet": frames[0] == CONTAINED,
            "metrics": metrics, "ignition": ignition, "note": note}


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def draw_grid(state, risk_map=None, risk_alpha=0.0, units=None, ignition=None,
              title="", size=6.2, wet=None):
    fig, ax = plt.subplots(figsize=(size, size), dpi=110)
    fig.patch.set_facecolor("white")
    shown = state.astype(int).copy()
    if wet is not None:
        shown[wet & (state == CONTAINED)] = WET
    ax.imshow(shown, cmap=STATE_CMAP, vmin=-0.5, vmax=4.5, interpolation="nearest")
    if risk_map is not None and risk_alpha > 0:
        top = float(risk_map.max()) or 1.0
        # sqrt stretch: risk is heavily skewed toward 0, this keeps mid-risk visible
        masked = np.ma.masked_where(state != UNBURNED, np.sqrt(np.clip(risk_map / top, 0, 1)))
        ax.imshow(masked, cmap="Purples", vmin=0, vmax=1, alpha=risk_alpha,
                  interpolation="nearest")
    if units:
        for k, (r, c, tgt) in enumerate(units):
            if tgt is not None:
                ax.plot([c, tgt[1]], [r, tgt[0]], color="white", lw=1.2, ls="--", alpha=0.9)
            ax.scatter([c], [r], s=95, c="white", edgecolors=INK, linewidths=1.6, zorder=5)
            ax.text(c, r, str(k), ha="center", va="center", fontsize=6.5, color=INK,
                    zorder=6, fontweight="bold")
    if ignition is not None:
        ax.scatter([ignition[1]], [ignition[0]], marker="*", s=170, c="#ec4647",
                   edgecolors="white", linewidths=1.0, zorder=7)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("col / x  (100 m cells, west → east)", fontsize=8, color=INK2)
    ax.set_ylabel("row / y  (north → south)", fontsize=8, color=INK2)
    ax.tick_params(labelsize=7, colors=INK2)
    for s in ax.spines.values():
        s.set_color("#c2c2c2")
    handles = [Patch(color=STATE_COLORS[k], label=STATE_LABELS[k]) for k in range(5)]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="Unit"))
    handles.append(plt.Line2D([], [], marker="*", ls="", color="#ec4647", ms=10, label="Ignition"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4,
              fontsize=7, frameon=False, handlelength=1.2, columnspacing=0.9)
    fig.tight_layout()
    return fig


def show(fig, slot=None):
    (slot or st).pyplot(fig, clear_figure=True)
    plt.close(fig)


def counts(state, wet):
    c = {STATE_LABELS[k]: int((state == k).sum()) for k in (UNBURNED, BURNING, BURNED)}
    c[STATE_LABELS[CONTAINED]] = int(((state == CONTAINED) & ~wet).sum())
    c[STATE_LABELS[WET]] = int(((state == CONTAINED) & wet).sum())
    return c


def fmt_min(v, ticks, tick_min=10):
    return f"{v:.0f} min" if v is not None else f"not contained in {ticks * tick_min:.0f} min"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("🔥 The Fireline")
st.sidebar.caption("Mission 01 · 64×64 grid · 100 m cells · 10-min ticks")
folder = st.sidebar.text_input("Data folder", "data")

try:
    arrays, dq = load_data(folder)
except Exception as exc:
    st.error(f"Could not load data from '{folder}': {type(exc).__name__}: {exc}")
    st.stop()
risk_map, pm = load_risk(folder)
H, W = arrays["elevation"].shape
d_speed, d_dir = wind_defaults(arrays)

st.sidebar.subheader("Scenario")
seed = int(st.sidebar.number_input("Random seed", 0, 10_000, DEFAULT_SEED, step=1))
ign_r = st.sidebar.slider("Ignition row (y)", 0, H - 1, min(DEFAULT_IGNITION[0], H - 1))
ign_c = st.sidebar.slider("Ignition col (x)", 0, W - 1, min(DEFAULT_IGNITION[1], W - 1))
max_ticks = st.sidebar.slider("Max ticks (10 min each)", 12, 240, 120, step=6)

st.sidebar.subheader("Weather")
wind_speed = st.sidebar.slider("Mean wind speed (m/s)", 0.0, 25.0, float(d_speed), step=0.5,
                               help=f"Dataset mean ≈ {d_speed} m/s. Other values rescale the "
                                    "spatial wind field to this mean.")
wind_dir = st.sidebar.slider("Prevailing wind direction (° from)", 0, 355, int(d_dir), step=5,
                             help=f"Meteorological: direction the wind blows FROM. Dataset ≈ {d_dir}°. "
                                  "Other values rotate the whole wind field.")

st.sidebar.subheader("Fleet")
n_units = st.sidebar.slider("Fleet size (units)", 1, 16, 6)

st.sidebar.subheader("Display")
risk_alpha = st.sidebar.slider("AI risk overlay opacity", 0.0, 1.0, 0.55, step=0.05)

scenario = dict(seed=seed, ign=(ign_r, ign_c), n_units=n_units, wind_speed=wind_speed,
                wind_dir=wind_dir, max_ticks=max_ticks)
if (wind_speed, wind_dir) == (d_speed, d_dir):
    st.sidebar.caption("Wind: dataset field (unchanged)")
else:
    st.sidebar.caption("Wind: dataset field rescaled / rotated")

st.title("Mission 01 · The Fireline")
tab1, tab2, tab3 = st.tabs(["🔥 Live Simulation & Controls",
                            "📊 Baseline vs Optimized",
                            "🧪 Data Quality & Model Validation"])

# ---------------------------------------------------------------------------
# Tab 1 - live simulation
# ---------------------------------------------------------------------------
with tab1:
    strategy = st.radio("Dispatch strategy", ["Optimized", "Baseline", "No suppression"],
                        horizontal=True)
    run = simulate(folder, strategy, **scenario)
    if run is None:
        st.error("No ignitable cell exists on this grid.")
        st.stop()
    if run["note"]:
        st.warning(run["note"])
    frames, units_log = run["frames"], run["units"]
    n_frames = len(frames)

    left, right = st.columns([3, 2], gap="large")
    with right:
        tick = st.slider("Tick", 0, n_frames - 1, n_frames - 1,
                         help="Scrub through the run (each tick = 10 minutes).")
        c1, c2 = st.columns(2)
        play = c1.button("▶ Play from start", width="stretch")
        speed = c2.select_slider("Speed", ["slow", "normal", "fast"], value="normal")
        stats_slot = st.empty()
        m = run["metrics"]
        st.markdown("**Final outcome**")
        f1, f2 = st.columns(2)
        f1.metric("Burned area", f"{m['total_burned_hectares']:.0f} ha", border=True)
        f2.metric("Containment", fmt_min(m["containment_time_minutes"], m["ticks_elapsed"]),
                  border=True)
        f3, f4 = st.columns(2)
        f3.metric("Unit travel", f"{m['total_unit_travel_distance_km']:.1f} km", border=True)
        f4.metric("Suppression actions", f"{m['total_resources_used']}", border=True)
        st.caption("Purple overlay = Random Forest risk on unburned cells (darker = higher). "
                   "Dashed lines show each unit's current target.")

    def render_tick(t, slot):
        units = units_log[t] if t < len(units_log) else []
        fig = draw_grid(frames[t], risk_map, risk_alpha, units, run["ignition"],
                        title=f"{strategy} · tick {t} · t = {t * 10} min ({t * 10 / 60:.1f} h)",
                        wet=run["wet"])
        show(fig, slot)
        c = counts(frames[t], run["wet"])
        stats_slot.dataframe(pd.DataFrame({"cells": c, "hectares": {k: v * 1.0 for k, v in c.items()}}),
                             width="stretch")

    with left:
        grid_slot = st.empty()
    if play:
        delay = {"slow": 0.35, "normal": 0.12, "fast": 0.02}[speed]
        step = max(1, n_frames // 60) if speed == "fast" else 1
        for t in list(range(0, n_frames, step)) + [n_frames - 1]:
            render_tick(t, grid_slot)
            time.sleep(delay)
    else:
        render_tick(tick, grid_slot)

# ---------------------------------------------------------------------------
# Tab 2 - comparison
# ---------------------------------------------------------------------------
with tab2:
    base_run = simulate(folder, "Baseline", **scenario)
    opt_run = simulate(folder, "Optimized", **scenario)
    b, o = base_run["metrics"], opt_run["metrics"]
    imp = compute_improvement(b, o)
    st.caption(f"Identical conditions: seed {seed}, ignition {base_run['ignition']}, "
               f"{n_units} units, wind {wind_speed} m/s from {wind_dir}°, "
               f"max {max_ticks} ticks. Only the dispatch policy differs.")

    def pct(key):
        v = imp.get(key)
        return "n/a" if v is None else f"{v:+.1f}%"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Hectares saved", f"{imp['burned_hectares_saved']:,.0f} ha",
              f"{pct('burned_area_reduction_pct')} burned area", delta_color="normal", border=True,
              help=f"Baseline {b['total_burned_hectares']:.0f} ha → Optimized {o['total_burned_hectares']:.0f} ha")
    bc, oc = b["containment_time_minutes"], o["containment_time_minutes"]
    k2.metric("Containment time (optimized)", fmt_min(oc, o["ticks_elapsed"]),
              (None if bc is None or oc is None else f"{oc - bc:+.0f} min vs baseline"),
              delta_color="inverse", border=True,
              help=f"Baseline: {fmt_min(bc, b['ticks_elapsed'])}")
    k3.metric("Unit travel (optimized)", f"{o['total_unit_travel_distance_km']:.1f} km",
              f"{o['total_unit_travel_distance_km'] - b['total_unit_travel_distance_km']:+.1f} km vs baseline",
              delta_color="inverse", border=True)
    k4.metric("Resources used (optimized)", f"{o['total_resources_used']} actions",
              f"{o['total_resources_used'] - b['total_resources_used']:+d} vs baseline",
              delta_color="inverse", border=True)

    st.markdown("##### Lower is better on every chart")
    charts = [("Burned area (ha)", "total_burned_hectares"),
              ("Containment time (min)", "containment_time_minutes"),
              ("Unit travel distance (km)", "total_unit_travel_distance_km"),
              ("Resources used (actions)", "total_resources_used")]
    cols = st.columns(4)
    for col, (label, key) in zip(cols, charts):
        bv, ov = b[key], o[key]
        with col:
            st.markdown(f"**{label}**")
            if bv is None or ov is None:
                st.info("Not contained in one of the runs: "
                        f"baseline {fmt_min(bv, b['ticks_elapsed'])}, "
                        f"optimized {fmt_min(ov, o['ticks_elapsed'])}.")
                continue
            df = pd.DataFrame({"Baseline": [bv], "Optimized": [ov]}, index=[label])
            st.bar_chart(df, color=[SERIES["Baseline"], SERIES["Optimized"]], stack=False,
                         height=240, x_label="", y_label="")
            st.caption(f"Baseline **{bv:,.1f}** · Optimized **{ov:,.1f}**")

    st.markdown("##### Final fire footprint (same seed)")
    m1, m2 = st.columns(2)
    with m1:
        show(draw_grid(base_run["frames"][-1], None, 0, base_run["units"][-1], base_run["ignition"],
                       title=f"Baseline · {b['total_burned_hectares']:.0f} ha burned", size=5.2,
                       wet=base_run["wet"]))
    with m2:
        show(draw_grid(opt_run["frames"][-1], None, 0, opt_run["units"][-1], opt_run["ignition"],
                       title=f"Optimized · {o['total_burned_hectares']:.0f} ha burned", size=5.2,
                       wet=opt_run["wet"]))

    table = pd.DataFrame({
        "Baseline": [b["total_burned_cells"], b["total_burned_hectares"],
                     fmt_min(bc, b["ticks_elapsed"]), b["active_burning_cells"], b["ticks_elapsed"],
                     round(b["total_unit_travel_distance_km"], 2), b["total_resources_used"],
                     b["actions_on_burning_cells"], b["actions_on_unburned_cells"]],
        "Optimized": [o["total_burned_cells"], o["total_burned_hectares"],
                      fmt_min(oc, o["ticks_elapsed"]), o["active_burning_cells"], o["ticks_elapsed"],
                      round(o["total_unit_travel_distance_km"], 2), o["total_resources_used"],
                      o["actions_on_burning_cells"], o["actions_on_unburned_cells"]],
    }, index=["Burned cells", "Burned hectares", "Containment time", "Active burning cells (end)",
              "Ticks elapsed", "Unit travel (km)", "Resources used", "  actions on burning cells",
              "  actions on unburned cells (firebreaks)"]).astype(str)
    with st.expander("Full metrics table", expanded=False):
        st.dataframe(table, width="stretch")

    st.markdown("##### Robustness: is one seed just lucky?")
    n_seeds = st.slider("Seeds to test", 5, 50, 20, step=5)
    if st.button("Run multi-seed comparison"):
        with st.spinner(f"Running {n_seeds} seeds x 2 strategies ..."):
            data = scenario_arrays(folder, wind_speed, wind_dir)
            rob = evaluate_over_seeds(data, risk_map, seeds=range(n_seeds),
                                      ignition=base_run["ignition"], max_ticks=max_ticks,
                                      fleet=make_fleet((H, W), n_units=n_units))
        r1, r2, r3 = st.columns(3)
        r1.metric("Mean burned, baseline", f"{rob['mean_baseline_hectares']:.0f} ha", border=True)
        r2.metric("Mean burned, optimized", f"{rob['mean_optimized_hectares']:.0f} ha",
                  None if rob["mean_burned_area_reduction_pct"] is None
                  else f"{-rob['mean_burned_area_reduction_pct']:.1f}%", delta_color="inverse",
                  border=True)
        r3.metric("Optimized better / tied / worse",
                  f"{rob['optimized_better']} / {rob['tied']} / {rob['optimized_worse']}", border=True)

# ---------------------------------------------------------------------------
# Tab 3 - data quality & model validation
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Data Quality Summary")
    dq_rows = []
    for title, key in (("Missing values fixed (spatial neighbour fill)", "missing_values_fixed"),
                       ("Duplicate rows removed", "duplicates_removed"),
                       ("Invalid rows dropped (bad / out-of-grid coords)", "invalid_rows_dropped"),
                       ("Out-of-range values clipped / wrapped", "values_clipped")):
        block = dq[key]
        detail = block.get("by_field", block.get("by_file", {}))
        dq_rows.append({"Check": title, "Total": block["total"],
                        "Breakdown": ", ".join(f"{k}: {v}" for k, v in detail.items()) or "-"})
    st.dataframe(pd.DataFrame(dq_rows), hide_index=True, width="stretch")
    st.caption(f"Files loaded: {', '.join(dq['files_loaded']) or 'none'}"
               + (f" · Skipped: {dq['files_skipped']}" if dq["files_skipped"] else ""))
    for w in dq["warnings"]:
        st.warning(w)

    st.subheader("Random Forest risk model")
    if not pm["trained"]:
        st.warning(f"No model trained; using heuristic risk = vegetation × (1 − moisture). "
                   f"Reason: {pm['fallback_reason']}")
    else:
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Accuracy (hold-out)", f"{pm['accuracy']:.3f}", border=True)
        v2.metric("Majority-class baseline", f"{pm['majority_baseline_accuracy']:.3f}", border=True)
        v3.metric("ROC-AUC", "n/a" if pm["roc_auc"] is None else f"{pm['roc_auc']:.3f}", border=True)
        v4.metric("Positive rate", f"{pm['positive_rate']:.1%}",
                  help=f"{pm['n_positive']} of {pm['n_cells']} cells; target {pm['target_used']}",
                  border=True)

        fc, rc = st.columns([3, 2], gap="large")
        with fc:
            st.markdown("**Feature importances** (mean decrease in impurity)")
            fi = pd.DataFrame({"feature": list(pm["feature_importance"].keys()),
                               "importance": list(pm["feature_importance"].values())})
            st.bar_chart(fi, x="feature", y="importance", horizontal=True, sort="-importance",
                         color=SERIES["Baseline"], height=280, x_label="importance", y_label="")
        with rc:
            st.markdown("**Top 5 highest-risk cells**")
            st.dataframe(pd.DataFrame(top_risk_cells(risk_map, 5),
                                      columns=["row (y)", "col (x)", "risk"]).round(4),
                         hide_index=True, width="stretch")

    rate_txt = "" if pm["positive_rate"] is None else f" ({pm['positive_rate']:.1%} of cells)"
    st.info(
        f"**Why accuracy alone is misleading here.** Burned cells are rare{rate_txt}, so a model "
        "that always predicts 'no fire' already scores the **majority-class baseline** accuracy. "
        "Accuracy only means something when compared against that number. **ROC-AUC** measures "
        "whether the model *ranks* risky cells above safe ones regardless of the class balance or "
        "the 0.5 threshold: 0.5 = random ranking, 1.0 = perfect. Ranking is what the dispatcher "
        "uses, so ROC-AUC is the metric that matters for this project."
    )
    if pm["trained"] and pm["roc_auc"] is not None and pm["roc_auc"] < 0.6:
        st.warning(
            f"On this dataset the hold-out ROC-AUC is {pm['roc_auc']:.2f}, i.e. the historical labels "
            "carry little learnable signal (few positives, noisy outcomes). The optimizer therefore "
            "uses the risk map only as a light tie-breaker (weight 0.3); its decisions are driven by "
            "the simulator's live spread probabilities."
        )
