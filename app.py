"""Ooty Hacks 2026 - Mission 01: The Fireline.  Round 2 interactive dashboard.

    streamlit run app.py

Fully offline: uses only the local data folder, numpy/pandas/scikit-learn,
matplotlib and Streamlit's built-in charts. All physics, prediction and dispatch
logic is imported from simulator.py / predictor.py / optimizer.py, so the dashboard
shows exactly what run_mission.py computes.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import altair as alt
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from convert_tfrecord import find_tfrecords, load_sample, scan, write_csvs  # noqa: E402
from data_pipeline import load_and_clean  # noqa: E402
from optimizer import (DEFAULT_IGNITION, DEFAULT_SEED, _target_values, baseline_strategy,  # noqa: E402
                       compute_improvement, evaluate_over_seeds, make_fleet,
                       optimized_strategy)
from predictor import top_risk_cells, train_and_predict  # noqa: E402
from simulator import (BURNED, BURNING, CONTAINED, NEIGHBORS, UNBURNED,  # noqa: E402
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


def store_uploads(files) -> str:
    """Save uploaded CSVs to a local temp folder and return its path. The folder name is a
    hash of the contents, so new files never reuse another dataset's cached results."""
    items = [(Path(f.name).name, f.getvalue()) for f in files]
    digest = hashlib.sha256()
    for name, body in items:
        digest.update(f"{name}:{len(body)}:".encode("utf-8") + body)
    target = Path(tempfile.gettempdir()) / "fireline_uploads" / digest.hexdigest()[:16]
    target.mkdir(parents=True, exist_ok=True)
    for i, (name, body) in enumerate(items):
        (target / f"{i:02d}_{name}").write_bytes(body)   # the prefix keeps same-named files apart
    return str(target)


@st.cache_data(show_spinner="Reading the fires in this file ...", max_entries=8)
def scan_fires(key: tuple, _source):
    return scan(_source)


@st.cache_data(show_spinner="Preparing this fire ...", max_entries=64)
def fire_folder(key: tuple, index: int, _source):
    """Write one .tfrecord fire as CSVs to a temp folder; return (folder, ignition cell)."""
    name = hashlib.sha256(repr((key, index)).encode("utf-8")).hexdigest()[:16]
    target = Path(tempfile.gettempdir()) / "fireline_uploads" / name
    return str(target), write_csvs(load_sample(_source, index)[1], target)


# Runs in its own process because Windows dialogs need a main thread.
DIALOG = """
import tkinter, tkinter.filedialog as fd
root = tkinter.Tk(); root.withdraw(); root.attributes("-topmost", True)
print(fd.askopenfilename(parent=root, title="Choose a .tfrecord file",
                         filetypes=[("TFRecord files", "*.tfrecord")]))
"""


def browse_tfrecord():
    """Button callback: choose a local .tfrecord file. Only its path is kept, because
    uploading would hold a copy of these 200 MB files in memory on every page refresh."""
    try:
        done = subprocess.run([sys.executable, "-c", DIALOG], capture_output=True, text=True,
                              encoding="utf-8", timeout=300, check=True,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    except (OSError, subprocess.SubprocessError):
        st.toast("The file window did not work. Type the file's path in the box instead.")
        return
    if path := done.stdout.strip():
        st.session_state["data_path"] = path
        st.session_state["upload_round"] = st.session_state.get("upload_round", 0) + 1   # clear uploads


def pick_fire(sources: list[tuple]) -> tuple:
    """Sidebar pickers for .tfrecord data, given (name, cache key, path) items."""
    n = 0
    if len(sources) > 1:
        n = st.sidebar.selectbox("File", range(len(sources)), format_func=lambda i: sources[i][0])
    name, key, source = sources[n]
    fires = {i: (a, b) for i, a, b in scan_fires(key, source)}
    if not fires:
        raise ValueError(f"no clean fire found in {name}")
    index = st.sidebar.selectbox(
        f"Fire ({len(fires)} usable)", list(fires),
        format_func=lambda i: f"#{i} · {fires[i][0]} cells burning on day 1",
        help="Largest fires first. Each fire is its own 64×64 map.")
    return fire_folder(key, index, source)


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


# ---------------------------------------------------------------------------
# Priority cells: which cell is next, and why
# ---------------------------------------------------------------------------
RISK_WEIGHT = 0.3   # same AI-risk weight the optimized dispatcher uses
TOP_N = 10
COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
# Optional weather columns: shown when a dataset has them, never required.
OPTIONAL_WEATHER = {
    "Temperature": (("temperature", "temp", "air_temperature", "temperature_c", "temp_c",
                     "temperature_f", "temperature_(c)"), +1),
    "Humidity": (("humidity", "relative_humidity", "rh", "humidity_pct", "humidity_%"), -1),
}


def compass(deg: float) -> str:
    return COMPASS[int(round((deg % 360) / 45)) % 8]


def priority_table(data: dict, risk: np.ndarray, state: np.ndarray):
    """(sim, P(ignite next tick), ranking) for one recorded frame.

    The score is the optimizer's own target value, so this ranking is what the optimized
    dispatcher sees before travel time: P(ignite) x (1 + expected onward spread),
    scaled by (1 + 0.3 x normalised AI risk). With no fire next to any unburned cell the
    ranking falls back to AI risk alone ("live" is False)."""
    sim = WildfireSimulator(data, seed=0)
    sim.state = state.copy()
    p_ignite = sim.ignition_probability()
    value = np.where(state == UNBURNED, _target_values(sim, risk, RISK_WEIGHT), 0.0)
    live = bool((value > 0).any())
    score = value if live else np.where(state == UNBURNED, risk, 0.0)
    flat = score.ravel()
    order = np.argsort(-flat, kind="stable")
    order = order[flat[order] > 0]
    rank = np.zeros(flat.size, dtype=int)
    rank[order] = np.arange(1, len(order) + 1)
    top = float(flat.max()) or 1.0
    cells = [(int(i // state.shape[1]), int(i % state.shape[1])) for i in order[:TOP_N]]
    return {"sim": sim, "p": p_ignite, "live": live, "score": 100.0 * score / top,
            "rank": rank.reshape(state.shape), "n_ranked": len(order), "top": cells}


def fire_source(sim, state, data, r, c):
    """The neighbour cell fire would arrive from: (source_row, source_col, kind, distance_cells).
    kind: 'adjacent' (strongest burning neighbour), 'distant' (side facing the nearest
    burning cell) or 'hypothetical' (no fire: the most dangerous neighbour)."""
    H_, W_ = state.shape
    near = []
    for k, (dr, dc) in enumerate(NEIGHBORS):
        sr, sc = r - dr, c - dc
        if 0 <= sr < H_ and 0 <= sc < W_:
            near.append((float(sim._spread_p[k][sr, sc]), sr, sc))
    hot = [n for n in near if state[n[1], n[2]] == BURNING]
    if hot:
        _, sr, sc = max(hot)
        return sr, sc, "adjacent", 1.0
    burning = np.argwhere(state == BURNING)
    burning = burning[(burning != (r, c)).any(axis=1)]
    if len(burning):
        d = np.hypot(burning[:, 0] - r, burning[:, 1] - c)
        br, bc = burning[int(np.argmin(d))]
        ang = int(round(np.degrees(np.arctan2(bc - c, r - br)) / 45)) % 8
        dr, dc = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))[ang]
        return (int(np.clip(r + dr, 0, H_ - 1)), int(np.clip(c + dc, 0, W_ - 1)),
                "distant", float(d.min()))
    _, sr, sc = max(near)
    return sr, sc, "hypothetical", 0.0


def impact(mult: float) -> str:
    return "High" if mult >= 1.15 else ("Low" if mult <= 0.87 else "Medium")


def explain_cell(data: dict, sim, state, r: int, c: int) -> dict:
    """Split the simulator's spread probability into its factors for cell (r, c).
    Each multiplier is relative to a neutral case: median fuel / median moisture on this
    map, calm air, flat ground. These are the simulator's own formulas, not a surrogate."""
    P = sim.params
    sr, sc, kind, dist = fire_source(sim, state, data, r, c)
    dr, dc = r - sr, c - sc
    elev = data["elevation"]

    # slope, from the cell the fire comes from to this one
    rise = float(elev[r, c] - elev[sr, sc])
    slope = float(np.degrees(np.arctan(rise / (P.cell_size_m * np.hypot(dr, dc)))))
    m_slope = float(np.exp(P.slope_coeff * slope))
    direction = "uphill" if slope > 0.5 else ("downhill" if slope < -0.5 else "level")
    if min(elev.shape) >= 2:
        gr, gc = np.gradient(elev, P.cell_size_m)
        local = float(np.degrees(np.arctan(np.hypot(gr[r, c], gc[r, c]))))
    else:
        local = 0.0

    # wind at the source cell (that is where the simulator reads it)
    v = max(float(data["wind_speed"][sr, sc]), 0.0)
    w_from = float(data["wind_direction"][sr, sc]) % 360
    w_to = (w_from + 180) % 360 if P.wind_direction_is_from else w_from
    if not P.wind_direction_is_from:
        w_from = (w_to + 180) % 360
    bearing = float(np.degrees(np.arctan2(dc, -dr))) % 360
    cos_t = float(np.cos(np.radians(bearing - w_to)))
    m_wind = float(np.exp(P.wind_c1 * v) * np.exp(P.wind_c2 * v * (cos_t - 1)))
    push = ("calm" if v < 0.5 else "toward" if cos_t >= 0.5 else "away" if cos_t <= -0.5 else "across")

    # fuel and moisture, relative to the typical cell on this map
    veg = np.clip(data["vegetation_density"], 0, 1)
    dry = np.clip(1 - data["moisture"] / P.moisture_extinction, 0, 1)
    fuel, moist = float(veg[r, c]), float(data["moisture"][r, c])
    m_fuel = fuel / max(float(np.median(veg)), 1e-6)
    m_dry = float(dry[r, c]) / max(float(np.median(dry)), 1e-6)
    fuel_txt = "light" if fuel < 0.3 else ("moderate" if fuel < 0.6 else "heavy")
    dry_txt = ("too wet to burn" if dry[r, c] <= 0 else "very dry" if moist < 0.2 else
               "dry" if moist < 0.4 else "damp" if moist < 0.6 else "wet")

    src = {"adjacent": f"burning cell ({sr}, {sc})",
           "distant": f"side facing the nearest fire, {dist * P.cell_size_m:.0f} m away",
           "hypothetical": f"no active fire; worst-case neighbour ({sr}, {sc})"}[kind]
    push_txt = {"toward": "pushing flames TOWARD this cell", "away": "pushing flames AWAY from this cell",
                "across": "blowing across this cell", "calm": "calm"}[push]
    speed_txt = {"uphill": "faster", "downhill": "slower", "level": "no slope effect"}[direction]
    rows = [
        ("Elevation & slope", f"{elev[r, c]:.0f} m, local slope {local:.1f}°", m_slope,
         f"Fire arrives {direction} ({slope:+.0f}°): {speed_txt}"),
        ("Wind", f"{v:.1f} m/s from {compass(w_from)} ({w_from:.0f}°)", m_wind, push_txt.capitalize()
         if push == "calm" else push_txt[0].upper() + push_txt[1:]),
        ("Fuel (vegetation)", f"{fuel:.2f}", m_fuel, f"{fuel_txt.capitalize()} fuel load"),
        ("Moisture", f"{moist:.2f}", m_dry, dry_txt.capitalize()),
    ]
    phrases = {
        "Elevation & slope": f"fire arriving {direction} ({slope:+.0f}°)",
        "Wind": (f"calm air" if push == "calm" else
                 f"{compass(w_from)} wind ({v:.0f} m/s) " +
                 {"toward": "pushing flames toward it", "away": "pushing flames away from it",
                  "across": "blowing across it"}[push]),
        "Fuel (vegetation)": f"{fuel_txt} fuel ({fuel:.2f})",
        "Moisture": (f"low moisture ({moist:.2f})" if moist < 0.4 else f"high moisture ({moist:.2f})" if moist >= 0.6
                     else f"{'drier' if m_dry >= 1 else 'wetter'} than typical ground (moisture {moist:.2f})"),
    }

    extras = []
    for label, (names, sign) in OPTIONAL_WEATHER.items():
        key = next((n for n in names if n in data), None)
        if key is None:
            continue
        grid = np.asarray(data[key], dtype=float)
        x = float(grid[r, c])
        pct = float((grid < x).mean() + 0.5 * (grid == x).mean())
        hot = pct if sign > 0 else 1 - pct
        extras.append((label, f"{x:.1f}", "High" if hot >= 0.75 else "Low" if hot <= 0.25 else "Medium",
                       f"Above {pct:.0%} of map; not in spread model"))
    n_burning = sum(state[r + a, c + b] == BURNING for a, b in NEIGHBORS
                    if 0 <= r + a < state.shape[0] and 0 <= c + b < state.shape[1])
    return {"rows": rows, "phrases": phrases, "extras": extras, "source": src, "kind": kind,
            "distance_m": dist * P.cell_size_m, "burning_neighbours": int(n_burning)}


def join_words(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def explain_text(why: dict, pr: dict, r, c, state, wet, risk, trusted: bool) -> str:
    """2-3 plain sentences built only from the numbers shown in the panel."""
    if state[r, c] == BURNING:
        return "This cell is **already burning**, so it is a suppression target now, not a predicted next one."
    if state[r, c] == BURNED:
        return "This cell has **already burned out**. No fuel is left, so it cannot ignite again."
    if state[r, c] == CONTAINED:
        return ("This cell is **too wet to burn** (moisture at or above the 0.80 limit), so fire cannot enter it."
                if wet[r, c] else "A crew has **already contained** this cell, so fire cannot enter it.")
    ranked = sorted(why["rows"], key=lambda x: -x[2])
    up = [why["phrases"][n] for n, _, m, _ in ranked if m >= 1.15][:3]
    down = [why["phrases"][n] for n, _, m, _ in reversed(ranked) if m <= 0.87][:2]
    p, rank = pr["p"][r, c], pr["rank"][r, c]
    if why["kind"] == "adjacent" and p > 0:
        k = why["burning_neighbours"]
        level = "High" if rank <= TOP_N else "Moderate" if pr["score"][r, c] >= 25 else "Low"
        near = f"{k} burning neighbour{'s' if k != 1 else ''}"
        first = (f"**{level} priority (rank {rank} of {pr['n_ranked']})**, mainly due to {join_words(up)}."
                 if up else f"**{level} priority (rank {rank} of {pr['n_ranked']})**, mainly because it has {near}; "
                            "no single terrain or weather factor stands out.")
        second = f" With {near}, it has a **{p:.0%} chance of igniting in the next 10 minutes**."
    elif why["kind"] == "distant" or pr["live"]:
        first = ("**Not an immediate target**: no burning cell that can spread here touches it "
                 f"(nearest fire {why['distance_m']:.0f} m away).")
        second = f" If the fire gets here, {join_words(up)} would help it ignite." if up else ""
    else:
        first = ("**No active fire can spread right now**, so this ranking uses AI risk only "
                 f"({risk[r, c]:.1%}" + (f", rank {rank})." if rank else ").")) 
        second = f" If a fire started next to it, {join_words(up)} would help it spread." if up else ""
        if not trusted:
            second += " Treat this ranking with caution: the AI model has weak validation on this data."
    third = f" Working against ignition: {join_words(down)}." if down else ""
    return first + second + third


def build_map(shown, risk, alpha, pr, units, ignition, cell, title):
    """Clickable grid. Every layer carries row/col, so a click on a marker also selects its cell."""
    H_, W_ = shown.shape
    px = max(3, 544 // max(H_, W_))
    rr, cc = np.mgrid[0:H_, 0:W_]
    rgb = np.array([[int(STATE_COLORS[k][i:i + 2], 16) for i in (1, 3, 5)] for k in range(5)], float)[shown]
    a = alpha * np.sqrt(np.clip(risk / (float(risk.max()) or 1.0), 0, 1)) * (shown == UNBURNED)
    rgb = np.rint(rgb * (1 - a[..., None]) + np.array([0x4b, 0x1d, 0x8f]) * a[..., None]).astype(int)
    df = pd.DataFrame({
        "row": rr.ravel(), "col": cc.ravel(),
        "color": [f"#{x:02x}{y:02x}{z:02x}" for x, y, z in rgb.reshape(-1, 3)],
        "State": [STATE_LABELS[k] for k in shown.ravel()],
        "AI risk": risk.ravel().round(4), "Ignites next tick": pr["p"].ravel().round(3),
        "Priority rank": [str(k) if k else "-" for k in pr["rank"].ravel()]})
    for name, off in (("x0", -.5), ("x1", .5)):
        df[name] = df["col"] + off
    for name, off in (("y0", -.5), ("y1", .5)):
        df[name] = df["row"] + off
    x = alt.X("x0:Q", title="col / x (west → east)",
              scale=alt.Scale(domain=[-.5, W_ - .5], nice=False, zero=False))
    y = alt.Y("y0:Q", title="row / y (north → south)",
              scale=alt.Scale(domain=[H_ - .5, -.5], nice=False, zero=False))
    pick = alt.selection_point(name="pick", fields=["row", "col"], on="click", clear=False, toggle=False)
    tip = ["row", "col", "State", alt.Tooltip("AI risk:Q", format=".1%"),
           alt.Tooltip("Ignites next tick:Q", format=".0%"), "Priority rank"]
    layers = [alt.Chart(df).mark_rect(cursor="pointer").encode(
        x=x, x2="x1", y=y, y2="y1", color=alt.Color("color:N", scale=None), tooltip=tip).add_params(pick)]

    def pts(rows, **extra):
        d = pd.DataFrame(rows, columns=["row", "col", *extra.get("cols", [])])
        return alt.Chart(d).encode(x="col:Q", y="row:Q")

    def box(cells, grow, color, width):   # outline drawn in cell units, so it always fits the grid
        d = pd.DataFrame(cells, columns=["row", "col"])
        h = 0.5 + grow
        d = d.assign(bx0=d["col"] - h, bx1=d["col"] + h, by0=d["row"] - h, by1=d["row"] + h)
        return alt.Chart(d).mark_rect(filled=False, stroke=color, strokeWidth=width).encode(
            x="bx0:Q", x2="bx1", y="by0:Q", y2="by1")

    tgt = [(i, r, c) for i, (ur, uc, t) in enumerate(units) if t is not None for r, c in ((ur, uc), t)]
    if tgt:
        layers.append(alt.Chart(pd.DataFrame(tgt, columns=["unit", "row", "col"])).mark_line(
            strokeDash=[4, 3], color=INK2, strokeWidth=1.2).encode(x="col:Q", y="row:Q", detail="unit:N"))
    layers.append(pts([ignition]).mark_point(shape="M0,-1L.23,-.31L.95,-.31L.36,.12L.59,.81L0,.38L-.59,.81L-.36,.12L-.95,-.31L-.23,-.31Z",
                                             size=120, filled=True, color="#ec4647", stroke="white",
                                             strokeWidth=1, opacity=1))
    if pr["top"]:
        layers.append(box(pr["top"], 0.0, "#d4006a", 2))
    if units:
        rows = [(r, c, str(i)) for i, (r, c, _) in enumerate(units)]
        layers.append(pts(rows, cols=["id"]).mark_point(shape="circle", size=190, filled=True, color="white",
                                                        stroke=INK, strokeWidth=1.6, opacity=1))
        layers.append(pts(rows, cols=["id"]).mark_text(fontSize=9, fontWeight="bold", color=INK)
                      .encode(text="id:N"))
    layers.append(box([cell], 0.45, INK, 3))
    return (alt.layer(*layers).properties(width=px * W_, height=px * H_, background="white",
                                          title=alt.Title(title, anchor="start", fontSize=13, color=INK))
            .configure_axis(grid=False, labelColor=INK2, titleColor=INK2, titleFontWeight="normal")
            .configure_view(stroke="#c2c2c2"))


def map_legend():
    def item(style, label):
        return (f'<span style="white-space:nowrap;margin-right:14px"><span style="display:inline-block;width:12px;'
                f'height:12px;box-sizing:border-box;vertical-align:-1px;margin-right:5px;{style}"></span>{label}</span>')
    items = [item(f"background:{STATE_COLORS[k]}", STATE_LABELS[k]) for k in range(5)]
    items += [item("background:#4b1d8f", "Higher AI risk"),
              item("border:2px solid #d4006a", f"Top {TOP_N} next priority"),
              item("border:3px solid #888", "Selected cell"),
              item("border:2px solid #888;border-radius:50%;background:white", "Unit (dashed line = target)"),
              '<span style="white-space:nowrap"><span style="color:#ec4647">★</span> Ignition</span>']
    st.markdown(f'<div style="font-size:0.8rem;line-height:1.9">{"".join(items)}</div>', unsafe_allow_html=True)


def factor_chart(rows):
    d = pd.DataFrame([{"Factor": n, "Effect": 100 * (m - 1), "Impact": impact(m),
                       "label": f"{100 * (m - 1):+.0f}%",
                       "color": "#dc3c3d" if m >= 1 else "#257de0"} for n, _, m, _ in rows])
    lo, hi = min(0, d["Effect"].min()), max(0, d["Effect"].max())
    pad = max(hi - lo, 20) * 0.22
    base = alt.Chart(d).encode(
        y=alt.Y("Factor:N", sort=None, title=None, axis=alt.Axis(labelLimit=160, ticks=False, domain=False)),
        x=alt.X("Effect:Q", title="Effect on spread chance vs neutral (%)",
                scale=alt.Scale(domain=[lo - pad, hi + pad], nice=False)),
        tooltip=["Factor", alt.Tooltip("Effect:Q", format="+.1f", title="Effect %"), "Impact"])
    bars = base.mark_bar(height=14).encode(color=alt.Color("color:N", scale=None))
    up = base.transform_filter("datum.Effect >= 0").mark_text(align="left", dx=5, color=INK).encode(text="label:N")
    dn = base.transform_filter("datum.Effect < 0").mark_text(align="right", dx=-5, color=INK).encode(text="label:N")
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#888").encode(x="x:Q")
    return (alt.layer(bars, zero, up, dn).properties(height=130, background="white")
            .configure_axis(gridColor=GRID, labelColor=INK, titleColor=INK2, titleFontWeight="normal")
            .configure_view(stroke=None))


# ---- inspector selection: one source of truth, st.session_state["cell"] ------
def pick_cell(cell):
    st.session_state["cell"] = cell
    # a new chart key clears the old click, so the same cell can be clicked again later
    st.session_state["map_gen"] = st.session_state.get("map_gen", 0) + 1


def on_map_click(key):
    picked = (st.session_state.get(key) or {}).get("selection", {}).get("pick") or []
    if picked and "row" in picked[0] and "col" in picked[0]:
        st.session_state["cell"] = (int(picked[0]["row"]), int(picked[0]["col"]))


def on_type_cell():
    pick_cell((int(st.session_state["insp_r"]), int(st.session_state["insp_c"])))


def inspector_panel(data, risk, state, wet, pr, cell):
    r, c = cell
    why = explain_cell(data, pr["sim"], state, r, c)
    label = STATE_LABELS[WET if wet[r, c] and state[r, c] == CONTAINED else int(state[r, c])]
    st.markdown(f"#### Why is this cell priority?\nCell **({r}, {c})** · {label}")
    trusted = pm["trained"] and (pm["roc_auc"] or 0) >= 0.6
    st.info(explain_text(why, pr, r, c, state, wet, risk, trusted))
    rank = pr["rank"][r, c]
    k1, k2 = st.columns(2)
    k1.metric("Priority rank", f"{rank} of {pr['n_ranked']}" if rank else "Unranked", border=True,
              help="Rank among unburned cells the fire can reach next tick." if pr["live"]
              else "No cell is under live threat, so this ranks unburned cells by AI risk alone.")
    k2.metric("Priority score", f"{pr['score'][r, c]:.0f} / 100", border=True,
              help="100 = the top cell right now. Score = chance of igniting × (1 + expected onward "
                   f"spread) × (1 + {RISK_WEIGHT} × relative AI risk): the optimizer's own target "
                   "value, before unit travel time.")
    k3, k4 = st.columns(2)
    k3.metric("Ignites next tick", f"{pr['p'][r, c]:.0%}", border=True,
              help="Spread urgency: the simulator's exact probability for the next 10 minutes.")
    k4.metric("AI risk", f"{risk[r, c]:.1%}", border=True,
              help=f"Random Forest risk; higher than {(risk < risk[r, c]).mean():.0%} of the map."
              if pm["trained"] else "Heuristic dryness score (no model was trained on this data).")
    return why


def factor_section(why):
    st.markdown("##### Factor-by-factor breakdown")
    st.caption(f"Fire direction used: {why['source']}.")
    a, b_ = st.columns([2, 3], gap="medium")
    with a:
        st.altair_chart(factor_chart(why["rows"]), theme=None, width="stretch")
    with b_:
        table = [{"Factor": n, "Value": v, "Risk impact": impact(m), "Meaning": t}
                 for n, v, m, t in why["rows"]]
        table += [{"Factor": n, "Value": v, "Risk impact": lvl, "Meaning": t}
                  for n, v, lvl, t in why["extras"]]
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    found = {e[0] for e in why["extras"]}
    absent = [n.lower() for n in OPTIONAL_WEATHER if n not in found]
    st.caption("Neutral = median fuel and moisture on this map, calm air, flat ground. "
               "High: raises spread by 15% or more. Low: cuts it by 13% or more."
               + (f" Not in this dataset: {join_words(absent)}." if absent else ""))


def fmt_min(v, ticks, tick_min=10):
    return f"{v:.0f} min" if v is not None else f"not contained in {ticks * tick_min:.0f} min"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("🔥 The Fireline")
st.sidebar.caption("Mission 01 · 64×64 grid · 100 m cells · 10-min ticks")
_OOTY_RESULTS = Path(__file__).resolve().parent / "results_ooty"
_view = st.sidebar.radio("View", ["Organiser data + Blackout", "Sandbox (any CSV data)"],
                         index=0 if (_OOTY_RESULTS / "ooty_results.json").is_file() else 1,
                         help="Organiser data: results of ooty_mission.py on the hackathon "
                              "datasets. Sandbox: the interactive simulator on any CSV data.")
if _view.startswith("Organiser"):
    import ooty_page
    ooty_page.render(_OOTY_RESULTS)
    st.stop()
uploads = st.sidebar.file_uploader(
    "Drop your CSV files here", type=["csv"], accept_multiple_files=True,
    key=f"uploads_{st.session_state.get('upload_round', 0)}",
    help="Add all files of the dataset together, for example the grid and the historical "
         "ignitions. Files are recognised by their columns, so any names work.")
st.sidebar.button("Browse for a .tfrecord file", on_click=browse_tfrecord, width="stretch",
                  help="For Next Day Wildfire Spread files. They are too big to upload, so they "
                       "are read from this computer's disk.")
st.session_state.setdefault("data_path", "data")
folder = st.sidebar.text_input("Or type a folder or .tfrecord path", key="data_path",
                               disabled=bool(uploads)).strip().strip('"')
source = "the uploaded files" if uploads else f"'{folder}'"
fire_start = None     # where a .tfrecord fire was already burning
try:
    records = [] if uploads else [(p.name, (str(p), p.stat().st_size, p.stat().st_mtime), str(p))
                                  for p in find_tfrecords(folder)]
    if records:
        folder, fire_start = pick_fire(records)
    elif uploads:
        folder = store_uploads(uploads)
except Exception as exc:
    st.error(f"Could not load data from {source}: {type(exc).__name__}: {exc}")
    st.stop()
if st.session_state.get("dataset") != folder:      # new data: forget the old inspected cell
    st.session_state["dataset"] = folder
    st.session_state.pop("cell", None)

try:
    arrays, dq = load_data(folder)
except Exception as exc:
    st.error(f"Could not load data from {source}: {type(exc).__name__}: {exc}")
    if uploads:
        st.info("The upload needs at least one grid CSV with x, y and value columns such as elevation, "
                "vegetation_density, moisture, wind_speed and wind_direction.")
    st.stop()
risk_map, pm = load_risk(folder)
H, W = arrays["elevation"].shape
d_speed, d_dir = wind_defaults(arrays)

st.sidebar.subheader("Scenario")
seed = int(st.sidebar.number_input("Random seed", 0, 10_000, DEFAULT_SEED, step=1))
ign_r = st.sidebar.slider("Ignition row (y)", 0, H - 1, min((fire_start or DEFAULT_IGNITION)[0], H - 1))
ign_c = st.sidebar.slider("Ignition col (x)", 0, W - 1, min((fire_start or DEFAULT_IGNITION)[1], W - 1))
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
@st.fragment   # a click on the map reruns only this tab, not the comparison charts
def live_tab():
    strategy = st.radio("Dispatch strategy", ["Optimized", "Baseline", "No suppression"],
                        horizontal=True)
    run = simulate(folder, strategy, **scenario)
    if run is None:
        st.error("No ignitable cell exists on this grid.")
        return
    if run["note"]:
        st.warning(run["note"])
    frames, units_log, wet = run["frames"], run["units"], run["wet"]
    n_frames = len(frames)
    data = scenario_arrays(folder, wind_speed, wind_dir)
    # Open on the busiest moment of the fire: at the end nothing is left to prioritise.
    peak = int(np.argmax((frames == BURNING).sum(axis=(1, 2))))

    def title(t):
        return f"{strategy} · tick {t} · t = {t * 10} min ({t * 10 / 60:.1f} h)"

    left, right = st.columns([3, 2], gap="large")
    with right:
        tick = st.slider("Tick", 0, n_frames - 1, peak,
                         help="Scrub through the run (each tick = 10 minutes). "
                              "Opens at the moment with the most burning cells.")
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        play = c1.button("▶ Play from start", width="stretch")
        speed = c2.select_slider("Speed", ["slow", "normal", "fast"], value="normal")

    if play:
        with left:
            slot = st.empty()
        delay = {"slow": 0.35, "normal": 0.12, "fast": 0.02}[speed]
        step = max(1, n_frames // 60) if speed == "fast" else 1
        for t in list(range(0, n_frames, step)) + [n_frames - 1]:
            show(draw_grid(frames[t], risk_map, risk_alpha, units_log[t], run["ignition"],
                           title=title(t), wet=wet), slot)
            time.sleep(delay)
        time.sleep(1)
        st.rerun()     # back to the clickable map

    state = frames[tick]
    pr = priority_table(data, risk_map, state)
    cell = st.session_state.get("cell")
    if cell is None or not (0 <= cell[0] < H and 0 <= cell[1] < W):
        cell = pr["top"][0] if pr["top"] else run["ignition"]   # follow the top cell until one is picked

    with left:
        shown = state.astype(int).copy()
        shown[wet & (state == CONTAINED)] = WET
        key = f"map_{st.session_state.get('map_gen', 0)}"
        st.caption("Click any cell to see why it is, or is not, a priority. Hover for quick values.")
        st.altair_chart(build_map(shown, risk_map, risk_alpha, pr, units_log[tick], run["ignition"],
                                  cell, title(tick)),
                        theme=None, width="content", key=key, selection_mode="pick",
                        on_select=lambda: on_map_click(key))
        map_legend()
        st.markdown(f"**Top {TOP_N} next-priority cells** (row, col)")
        if not pr["live"]:
            st.caption("No unburned cell is under live threat at this tick, so these are ranked by AI risk alone.")
        for start in range(0, len(pr["top"]), 5):
            cols = st.columns(5)
            for i, (col, rc) in enumerate(zip(cols, pr["top"][start:start + 5]), start=start + 1):
                col.button(f"{i}. ({rc[0]}, {rc[1]})", key=f"top_{i}", width="stretch",
                           type="primary" if rc == cell else "secondary",
                           on_click=pick_cell, args=(rc,))

    with right:
        st.session_state["insp_r"], st.session_state["insp_c"] = int(cell[0]), int(cell[1])
        i1, i2 = st.columns(2)
        i1.number_input("Inspect row (y)", 0, H - 1, key="insp_r", on_change=on_type_cell)
        i2.number_input("Inspect col (x)", 0, W - 1, key="insp_c", on_change=on_type_cell)
        why = inspector_panel(data, risk_map, state, wet, pr, cell)

    factor_section(why)

    st.markdown("##### Run summary")
    m = run["metrics"]
    s1, s2 = st.columns([2, 3], gap="large")
    with s1:
        cnt = counts(state, wet)
        st.dataframe(pd.DataFrame({f"Cells (= ha) at tick {tick}": cnt}), width="stretch")
    with s2:
        f1, f2 = st.columns(2)
        f1.metric("Final burned area", f"{m['total_burned_hectares']:.0f} ha", border=True)
        f2.metric("Containment", fmt_min(m["containment_time_minutes"], m["ticks_elapsed"]), border=True)
        f3, f4 = st.columns(2)
        f3.metric("Unit travel", f"{m['total_unit_travel_distance_km']:.1f} km", border=True)
        f4.metric("Suppression actions", f"{m['total_resources_used']}", border=True)


with tab1:
    live_tab()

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
