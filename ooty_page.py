"""Dashboard page for the organiser datasets: Mission 01 results and The Blackout.
Reads the outputs of ooty_mission.py (results_ooty/ by default); computes nothing heavy."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

INK, INK2 = "#191919", "#666666"
STATE_COLORS = ["#cfe3c4", "#f47230", "#3a3a3a", "#257de0"]       # unburned, burning, burned, firebreak
STATE_LABELS = ["Unburned", "Burning", "Burned", "Treated by a crew"]
ROCK = "#9aa6b2"
SERIES = {"baseline": "#257de0", "optimized": "#f47230"}
LAYERS = {"P(burning now)": "burning", "P(affected now)": "affected",
          "P(newly affected within 30 min)": "new3", "P(newly affected within 60 min)": "new6",
          "Latest sensor reading (last hour)": "latest_reading"}


@st.cache_data(show_spinner=False)
def load(folder: str, stamp: float):
    f = Path(folder)
    res = json.loads((f / "ooty_results.json").read_text(encoding="utf-8"))
    npz = np.load(f / "ooty_maps.npz")
    maps = {k: npz[k] for k in npz.files}
    plans = pd.read_csv(f / "blackout_dispatch.csv") if (f / "blackout_dispatch.csv").is_file() else pd.DataFrame()
    return res, maps, plans


def _axes(ax, title):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("col (west → east, 100 m)", fontsize=8, color=INK2)
    ax.set_ylabel("row (north → south)", fontsize=8, color=INK2)
    ax.tick_params(labelsize=7, colors=INK2)
    for s in ax.spines.values():
        s.set_color("#c2c2c2")


def _cell_rc(cell: str, H=64, W=64):
    n = int(cell.lstrip("C"))
    return (H - 1) - n // W, n % W


def prob_map(p, burnable, title, truth=None, plan=None, units=None, vmax=1.0, label="probability"):
    fig, ax = plt.subplots(figsize=(6.0, 5.4), dpi=110)
    shown = np.ma.masked_where(~burnable | np.isnan(p), p)
    im = ax.imshow(shown, cmap="Oranges", vmin=0, vmax=vmax, interpolation="nearest")
    ax.imshow(np.ma.masked_where(burnable, np.ones_like(p)), cmap=ListedColormap([ROCK]),
              interpolation="nearest")
    if truth is not None and truth.any():
        ax.contour(truth, levels=[0.5], colors=[INK], linewidths=1.1)
    if plan is not None and len(plan):
        for _, row in plan.iterrows():
            cells = [_cell_rc(c) for c in str(row.cells_to_treat).split()]
            ax.scatter([c for _, c in cells], [r for r, _ in cells], s=14, marker="s",
                       facecolors="none", edgecolors="#257de0", linewidths=1.2)
    if units:
        for uid, r, c in units:
            ax.scatter([c], [r], s=80, c="white", edgecolors=INK, linewidths=1.4, zorder=5)
            ax.text(c, r, uid[-1], ha="center", va="center", fontsize=6.5, color=INK, zorder=6)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(label, fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=7)
    _axes(ax, title)
    handles = [Patch(color=ROCK, label="Rock (cannot burn)")]
    if truth is not None:
        handles.append(plt.Line2D([], [], color=INK, label="True extent (CAL01 only)"))
    if plan is not None and len(plan):
        handles.append(plt.Line2D([], [], marker="s", ls="", mfc="none", mec="#257de0",
                                  label="Cells the units will treat"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3,
              fontsize=7, frameon=False)
    fig.tight_layout()
    return fig


def state_map(frame, burnable, units, title):
    fig, ax = plt.subplots(figsize=(6.0, 5.4), dpi=110)
    ax.imshow(frame, cmap=ListedColormap(STATE_COLORS), vmin=-0.5, vmax=3.5, interpolation="nearest")
    ax.imshow(np.ma.masked_where(burnable, np.ones(frame.shape)), cmap=ListedColormap([ROCK]),
              interpolation="nearest")
    for k, (r, c) in enumerate(units):
        ax.scatter([c], [r], s=80, c="white", edgecolors=INK, linewidths=1.4, zorder=5)
        ax.text(c, r, str(k + 1), ha="center", va="center", fontsize=6.5, color=INK, zorder=6)
    _axes(ax, title)
    handles = [Patch(color=c, label=l) for c, l in zip(STATE_COLORS, STATE_LABELS)] + \
              [Patch(color=ROCK, label="Rock")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5,
              fontsize=7, frameon=False)
    fig.tight_layout()
    return fig


def show(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def render(default_folder: Path):
    st.title("Mission 01 · organiser data + The Blackout")
    folder = st.sidebar.text_input("Results folder", str(default_folder))
    f = Path(folder)
    if not (f / "ooty_results.json").is_file():
        st.info("No results yet. Run this first (about 3 minutes):\n\n"
                "`python run_mission.py --input data_ooty --output results_ooty`")
        return
    res, maps, plans = load(str(f), (f / "ooty_results.json").stat().st_mtime)
    burnable = maps["burnable"].astype(bool)
    st.caption(f"Generated {res['generated_utc']} from `{res['input']}` · status {res['status']} · "
               f"run time {res['runtime_s']} s · stages: "
               + ", ".join(f"{k} {v}" for k, v in res["stages"].items()))
    for e in res.get("errors", []):
        st.error(f"{e['stage']}: {e['error']}")

    t1, t2, t3, t4 = st.tabs(["🛰️ Blackout: reconstruct & forecast", "🚒 Containment: baseline vs optimized",
                              "🎯 Model validation", "🧹 Data quality"])

    # ---- Blackout ----------------------------------------------------------
    with t1:
        keys = sorted({tuple(k.split("|")[:2]) for k in maps if k.count("|") == 2 and not k.startswith("replay")},
                      key=lambda sk: (sk[0] != "BLIND01", sk[0] != "BLIND02", sk[0], int(sk[1])))
        scen_list = list(dict.fromkeys(s for s, _ in keys))
        c1, c2, c3 = st.columns([1, 1, 2])
        scen = c1.selectbox("Scenario", scen_list)
        steps = [int(k) for s, k in keys if s == scen]
        step = c2.select_slider("Checkpoint step", steps, value=steps[0],
                                format_func=lambda k: f"{k} ({k * 10} min)")
        layer = c3.radio("Layer", list(LAYERS), horizontal=False)
        key = f"{scen}|{step}|{LAYERS[layer]}"
        truth_key = {"burning": "truth_burning", "affected": "truth_affected", "new3": "truth_new3",
                     "new6": "truth_new6"}.get(LAYERS[layer])
        truth = maps.get(f"{scen}|{step}|{truth_key}") if truth_key else None
        plan = plans[(plans.scenario_id == scen) & (plans.cutoff_step == step)] if len(plans) else None
        units = [(u["unit_id"], u["row"], u["col"]) for u in res.get("units", [])]
        m1, m2 = st.columns([3, 2], gap="large")
        with m1:
            show_plan = st.toggle("Show the 60-minute unit plan", value=True)
            show(prob_map(maps[key], burnable, f"{scen} · step {step} · {layer}",
                          truth=truth, plan=plan if show_plan else None,
                          units=units if show_plan else None,
                          label="reading (0-1)" if LAYERS[layer] == "latest_reading" else "probability"))
        with m2:
            exp = res.get("blackout_outputs", {}).get("expected_counts", {}).get(f"{scen}@{step}", {})
            if exp:
                st.markdown("**Expected cells (sum of probabilities)**")
                st.dataframe(pd.DataFrame({"target": list(exp), "expected cells": list(exp.values())}),
                             hide_index=True, width="stretch")
            if truth_key and f"{scen}|{step}|truth_affected" in maps:
                st.markdown("**True cells (CAL01)**")
                st.dataframe(pd.DataFrame({"target": ["burning_now", "affected_now", "new_affected_3",
                                                      "new_affected_6"],
                                           "true cells": [int(maps[f"{scen}|{step}|truth_{t}"].sum())
                                                          for t in ("burning", "affected", "new3", "new6")]}),
                             hide_index=True, width="stretch")
            d = res.get("checkpoint_dispatch", {}).get(f"{scen}@{step}")
            if d:
                st.markdown("**60-minute plan, scored on the uncertain fire**")
                st.dataframe(pd.DataFrame([{"strategy": n, "expected new cells (60 min)": v["expected_new_cells"],
                                            "cells treated": v["cells_treated"], "travel km": v["unit_travel_km"]}
                                           for n, v in d.items()]), hide_index=True, width="stretch")
                st.caption("Units start from their bases. Every strategy is scored on the same ensemble "
                           "members and random numbers, so the difference is the plan, not luck.")
        drops = res.get("sensors", {}).get("coverage_drops", {}).get(scen, [])
        if drops:
            st.warning("Sensor blackouts detected in this scenario: " + "; ".join(drops))

    # ---- Containment ---------------------------------------------------------
    with t2:
        comp = res.get("containment", {})
        if comp:
            rows = []
            for s, v in comp.items():
                for st_name in ("baseline", "optimized"):
                    x = v[st_name]
                    rows.append({"scenario": s, "strategy": st_name, "mean burned (ha)": x["mean_burned_area_ha"],
                                 "median burned (ha)": x["median_burned_area_ha"],
                                 "contained runs": f"{x['contained_runs']}/{res['settings']['seeds']}",
                                 "mean containment (min)": x.get("mean_containment_min",
                                                                 x["mean_containment_min_when_contained"]),
                                 "median containment (min)": x.get("median_containment_min"),
                                 "travel (km)": x["mean_unit_travel_km"], "cells treated": x["mean_cells_treated"],
                                 "refills": x["mean_refills"]})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            cols = st.columns(len(comp))
            for col, (s, v) in zip(cols, comp.items()):
                imp = v["improvement_pct"]
                col.metric(f"{s}: burned area", f"{v['optimized']['mean_burned_area_ha']:.0f} ha",
                           delta=f"-{imp['burned_area']}% vs baseline" if imp["burned_area"] is not None else None,
                           delta_color="inverse",
                           border=True,
                           help=f"Optimized better in {imp['seeds_optimized_better']} of "
                                f"{res['settings']['seeds']} seeds, tied in {imp['seeds_tied']}.")
                if imp.get("containment_time") is not None:
                    col.metric(f"{s}: containment time", f"{v['optimized']['mean_containment_min']:.0f} min",
                               delta=f"-{imp['containment_time']}% vs baseline", delta_color="inverse",
                               border=True,
                               help="Runs never contained count as the full 720-minute horizon. Over seeds "
                                    "where both strategies contained the fire: "
                                    f"{v['paired_containment_both_contained']['baseline_mean_min']} -> "
                                    f"{v['paired_containment_both_contained']['optimized_mean_min']} min.")
            st.caption("Same scenario weather, same ignition, same units (resources.csv) and the same random "
                       "numbers for both strategies; averaged over seeds. Containment time counts a fire "
                       "never contained as the full 720-minute horizon, so failures are not dropped.")
        st.markdown("#### Replay (seed 0)")
        r1, r2 = st.columns(2)
        scen_r = r1.selectbox("Scenario ", list(comp) or ["CAL01"], key="rep_s")
        strat = r2.radio("Strategy", ["baseline", "optimized"], horizontal=True, key="rep_t")
        fk = f"replay|{scen_r}|{strat}|frames"
        if fk in maps:
            frames, upos = maps[fk], maps[f"replay|{scen_r}|{strat}|units"]
            t = st.slider("Step (10 min each)", 0, len(frames) - 1, len(frames) - 1)
            show(state_map(frames[t], burnable, [tuple(p) for p in upos[t]],
                           f"{scen_r} · {strat} · step {t} ({t * 10} min) · "
                           f"{int(((frames[t] == 1) | (frames[t] == 2)).sum())} ha reached"))

    # ---- Validation ----------------------------------------------------------
    with t3:
        sm = res.get("spread_model", {})
        if sm:
            st.markdown(f"#### Spread model (learned from historical transitions): **{sm['chosen']}**")
            st.dataframe(pd.DataFrame(sm["candidates"]).T.reset_index(names="model"), hide_index=True,
                         width="stretch")
            st.caption(f"{sm['cv']}; {sm['n_rows']} transitions, {sm['positive_rate']:.1%} ignited.")
            if "coefficients_per_unit" in sm:
                st.caption("Effect per unit (log-odds): " + ", ".join(f"{k} {v:+}" for k, v in sm["coefficients_per_unit"].items()))
        if res.get("simulation_check"):
            st.markdown("#### Simulation vs CAL01 truth (no sensors)")
            st.dataframe(pd.DataFrame(res["simulation_check"]), hide_index=True, width="stretch")
        bv = res.get("blackout_validation")
        if bv:
            st.markdown("#### Blackout forecasts on CAL01 (held-out checkpoints)")
            rows = []
            for tgt, ev in bv["targets"].items():
                best = ev["assimilated_calibrated" if ev["calibration_used"] else "assimilated"]
                for name, sc in (("physics only", ev["physics_only"]), ("physics + sensors", best)):
                    rows.append({"target": tgt, "model": name, "average precision": sc["average_precision"],
                                 "ROC-AUC": sc["roc_auc"], "log loss": sc["log_loss"], "Brier": sc["brier"]})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(bv["method"] + ". Lower log loss / Brier is better; higher AP / AUC is better.")
        sens = res.get("sensors", {})
        if sens:
            st.markdown("#### Sensor reliability (CAL01)")
            st.dataframe(pd.DataFrame(sens["reliability_on_CAL01"]).T.reset_index(names="source"),
                         hide_index=True, width="stretch")
            dc = sens.get("drone_conflicts", {})
            st.caption(f"DRONE_A and DRONE_B saw the same cell at the same step {dc.get('cells_seen_by_both')} "
                       f"times and disagreed (one hot, one cold) {dc.get('disagree_hot_vs_cold')} times. "
                       "The particle filter weighs each source by its own measured error pattern.")

    # ---- Data quality ---------------------------------------------------------
    with t4:
        rows = [{"file": fn, "check": k.replace("_", " "), "count": str(v)}
                for fn, rep in res.get("data_quality", {}).items() for k, v in rep.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        ad = res.get("adaption_ai", {})
        st.markdown("#### Adaption AI")
        if ad.get("files"):
            st.json(ad)
        else:
            st.info(ad.get("note", "") + (f" Upload file prepared: `{ad['upload_file']}`." if ad.get("upload_file") else ""))
