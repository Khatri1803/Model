"""Ooty Hacks 2026, Mission 01 (The Fireline) + 12th-hour bonus (The Blackout), run on the
organiser datasets.

    python ooty_mission.py --input F:/dataooty/dataset --output results_ooty

Stages (each one isolated: a failure is recorded and the rest still run)
  1. Data cleaning           ooty_data.load_dataset: units, duplicates, -999, sensor artifacts
  2. Spread model            learned from historical_transitions.csv, cross-validated by
                             historical scenario; optional Adaption AI data (see --adaption)
  3. Simulation check        physics-only runs vs the CAL01 truth at every checkpoint
  4. Blackout forecasts      particle filter over the spread model + thermal packets that had
                             arrived by each checkpoint; CAL01 scored on held-out checkpoints;
                             BLIND01 / BLIND02 predictions written
  5. Checkpoint dispatch     60-minute plans for the real units under uncertainty
  6. Containment comparison  baseline vs optimized over many seeds, same conditions

Outputs (in --output)
  ooty_results.json          every metric and setting
  blackout_predictions.csv   per scenario, checkpoint and cell: probabilities (columns named
                             like calibration_truth.csv)
  blackout_dispatch.csv      per checkpoint and unit: the cells to treat, in order
  ooty_maps.npz              arrays for the dashboard
Offline only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ooty_data import Dataset, load_dataset  # noqa: E402
from ooty_dispatch import plan_checkpoint, run_containment  # noqa: E402
from ooty_model import FEATURES, Forecaster, SensorModel, SpreadModel, labelled_packets  # noqa: E402

# Settings chosen on CAL01 with held-out checkpoints (README: "Blackout tuning").
BURN_TICKS = 5          # a cell burns for 5 steps (50 min); CAL01 truth says ~half of the
                        # cells ignited in the last 12 steps are still burning
MEMBERS = 200           # ensemble size (400 gave no gain)
TEMPER = 0.03           # weight of each thermal reading in the particle filter
TARGETS = (("burning", "burning", "burning_now"), ("affected", "affected", "affected_now"),
           ("new3", "new3", "new_affected_3"), ("new6", "new6", "new_affected_6"))


def log(msg: str):
    print(msg, flush=True)


def coherent(o: dict) -> dict:
    """Make the four probabilities logically consistent after per-target calibration:
    burning implies affected, and spread within 60 min includes spread within 30 min."""
    o["affected"] = np.maximum(o["affected"], o["burning"])
    o["new3"] = np.minimum(o["new3"], 1.0 - o["affected"])
    o["new6"] = np.minimum(np.maximum(o["new6"], o["new3"]), 1.0 - o["affected"])
    return o


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    if y.min() == y.max():
        return {"n": int(len(y)), "positives": int(y.sum())}
    return {"roc_auc": round(float(roc_auc_score(y, p)), 4),
            "average_precision": round(float(average_precision_score(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 5),
            "log_loss": round(float(log_loss(y, p)), 4),
            "positives": int(y.sum()), "n": int(len(y))}


# --------------------------------------------------------------------------
# Adaption AI (data preparation platform; the core run stays offline)
# --------------------------------------------------------------------------
def load_adaption(paths: list[Path], real: pd.DataFrame, report: dict) -> pd.DataFrame | None:
    """Validate spread-transition rows prepared with Adaption AI (same columns as
    historical_transitions.csv). Invalid rows and exact copies of real rows are dropped."""
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        df.columns = [c.strip().lower() for c in df.columns]
        missing = [c for c in FEATURES + ["ignited_next_step"] if c not in df.columns]
        if missing:
            report["files"][p.name] = f"skipped: missing columns {missing}"
            continue
        for c in FEATURES + ["ignited_next_step"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        n0 = len(df)
        ok = (df[FEATURES + ["ignited_next_step"]].notna().all(axis=1)
              & df.fuel_density.between(0, 1) & df.moisture.between(0, 1)
              & df.slope_deg.between(-60, 60) & df.wind_toward_target_ms.between(-40, 40)
              & (np.isclose(df.distance_m, 100, atol=1) | np.isclose(df.distance_m, 141.42, atol=1))
              & df.ignited_next_step.isin([0, 1]))
        df = df[ok].drop_duplicates(FEATURES + ["ignited_next_step"])
        key = lambda d: d[FEATURES + ["ignited_next_step"]].round(3).astype(str).agg("|".join, axis=1)
        copies = key(df).isin(set(key(real)))
        df = df[~copies]
        report["files"][p.name] = {"rows": n0, "invalid_dropped": int((~ok).sum()),
                                   "copies_of_real_rows_dropped": int(copies.sum()),
                                   "rows_kept": int(len(df))}
        frames.append(df[FEATURES + ["ignited_next_step"]])
    return pd.concat(frames, ignore_index=True) if frames else None


# --------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fireline on the organiser datasets (+ Blackout)")
    ap.add_argument("--input", default="data_ooty", help="folder with the organiser CSV files")
    ap.add_argument("--output", default="results_ooty", help="folder for the outputs")
    ap.add_argument("--adaption", nargs="*", default=None,
                    help="CSV files of spread transitions prepared with Adaption AI "
                         "(default: any adaption*.csv in --input or in ./adaption)")
    ap.add_argument("--seeds", type=int, default=20, help="seeds for the containment comparison")
    ap.add_argument("--members", type=int, default=MEMBERS, help="ensemble size")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    R: dict = {"mission": "Ooty Hacks 2026 - Mission 01: The Fireline + The Blackout",
               "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "input": str(args.input), "settings": {"burn_ticks": BURN_TICKS, "members": args.members,
                                                      "sensor_temper": TEMPER, "seeds": args.seeds},
               "stages": {}, "errors": []}

    def fail(stage, exc):
        R["stages"][stage] = "FAILED"
        R["errors"].append({"stage": stage, "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(limit=4)})
        log(f"      FAILED: {type(exc).__name__}: {exc}")

    def save():
        R["runtime_s"] = round(time.perf_counter() - t0, 1)
        (out_dir / "ooty_results.json").write_text(json.dumps(R, indent=2, default=float), encoding="utf-8")

    log("=" * 70)
    log("FIRELINE on organiser data  |  Mission 01 + The Blackout")
    log("=" * 70)

    # ---- 1. data ------------------------------------------------------------
    log("[1/6] Cleaning the datasets ...")
    try:
        ds: Dataset = load_dataset(args.input)
        R["data_quality"] = ds.report
        R["grid"] = {"rows": ds.H, "cols": ds.W, "cell_m": 100, "step_min": 10}
        R["units"] = [vars(u) for u in ds.units]
        R["stages"]["data"] = "PASSED"
        for f, rep in ds.report.items():
            fixes = {k: v for k, v in rep.items() if isinstance(v, int) and v and k not in
                     ("cells_present", "packets_used", "rows_used", "scenario_checkpoints")}
            log(f"      {f}: {fixes or 'clean'}")
    except Exception as exc:
        fail("data", exc)
        save()
        return 1

    # ---- 2. spread model ------------------------------------------------------
    log("[2/6] Learning fire spread from historical_transitions.csv ...")
    spread = None
    try:
        paths = [Path(p) for p in args.adaption] if args.adaption is not None else sorted(
            set(Path(args.input).glob("adaption*.csv")) | set(Path("adaption").glob("*.csv")))
        ad_rep = {"files": {}, "used": False}
        extra = load_adaption(paths, ds.transitions, ad_rep) if paths else None
        spread = SpreadModel().fit(ds.transitions)
        if extra is not None and len(extra):
            with_extra = SpreadModel().fit(ds.transitions, extra)
            a = spread.validation["candidates"][spread.name]["log_loss"]
            b = with_extra.validation["candidates"][with_extra.name]["log_loss"]
            ad_rep.update(cv_log_loss_real_only=a, cv_log_loss_with_adaption=b, used=b < a)
            if b < a:
                spread = with_extra
            log(f"      Adaption AI rows: {len(extra)}  CV log loss {a} -> {b}  "
                f"({'used' if b < a else 'not used: no gain on real data'})")
        elif not paths:
            ad_rep["note"] = ("No Adaption AI file found. Put Adaption-prepared transitions "
                              "(same columns as historical_transitions.csv) in adaption/*.csv.")
        # Cleaned training data, ready to upload to Adaption AI for augmentation; files it
        # returns go in adaption/ and are validated and A/B-tested above on the next run.
        up = out_dir / "adaption_upload"
        up.mkdir(exist_ok=True)
        ds.transitions.to_csv(up / "historical_transitions_clean.csv", index=False)
        ad_rep["upload_file"] = str((up / "historical_transitions_clean.csv").as_posix())
        R["adaption_ai"] = ad_rep
        R["spread_model"] = spread.validation
        v = spread.validation["candidates"][spread.name]
        log(f"      chosen: {spread.name}  CV ROC-AUC {v['roc_auc']}  log loss {v['log_loss']} "
            f"(constant rate {spread.validation['candidates']['constant_rate']['log_loss']})")
        R["stages"]["spread_model"] = "PASSED"
    except Exception as exc:
        fail("spread_model", exc)
        save()
        return 1

    fc = Forecaster(ds, spread, None, n=args.members, burn_ticks=BURN_TICKS, temper=TEMPER)
    cal = [s for s in ds.scenarios.scenario_id if any(k[0] == s for k in ds.truth)]
    cps = {s: sorted(g.cutoff_step.astype(int)) for s, g in ds.checkpoints.groupby("scenario_id")}
    maps = {}

    # ---- 3. simulation check ---------------------------------------------------
    log("[3/6] Checking the simulation against the CAL01 truth (no sensors) ...")
    physics = {}
    try:
        rows = []
        for s in cal:
            for k in cps[s]:
                o = fc.forecast(s, k, assimilate=False)
                physics[(s, k)] = o
                T = ds.truth[(s, k)]
                rows.append({"scenario": s, "checkpoint": k,
                             "true_affected": int(T["affected"].sum()),
                             "simulated_affected": round(float(o["affected"].sum()), 1),
                             "true_burning": int(T["burning"].sum()),
                             "simulated_burning": round(float(o["burning"].sum()), 1),
                             "affected_roc_auc": round(float(roc_auc_score(T["affected"].ravel(),
                                                                            o["affected"].ravel())), 4)})
                log(f"      {s} step {k}: affected true {rows[-1]['true_affected']} / sim "
                    f"{rows[-1]['simulated_affected']}, burning {rows[-1]['true_burning']} / "
                    f"{rows[-1]['simulated_burning']}, AUC {rows[-1]['affected_roc_auc']}")
        R["simulation_check"] = rows
        R["stages"]["simulation_check"] = "PASSED"
    except Exception as exc:
        fail("simulation_check", exc)

    # ---- 4. blackout forecasts -----------------------------------------------
    log("[4/6] Blackout: reconstructing the fire from sensor packets ...")
    try:
        m = ds.burnable.ravel()
        loco = {}
        for s in cal:
            for k in cps[s]:
                lab = labelled_packets(ds, s, [c for c in cps[s] if c != k])
                fc.sensors = SensorModel().fit(lab.value, lab.source_id, lab.state)
                loco[(s, k)] = fc.forecast(s, k)
        # calibration (isotonic), fitted on the OTHER checkpoints for each held-out one
        evaluation, calibrators = {}, {}
        for name, key, col in TARGETS:
            y = {sk: ds.truth[sk][key].ravel()[m] for sk in loco}
            raw = {sk: loco[sk][name].ravel()[m] for sk in loco}
            cal_p = {}
            for sk in loco:
                others = [o for o in loco if o != sk]
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
                    np.concatenate([raw[o] for o in others]), np.concatenate([y[o] for o in others]))
                cal_p[sk] = iso.predict(raw[sk])
            Y = np.concatenate(list(y.values()))
            phys = np.concatenate([physics[sk][name].ravel()[m] for sk in loco]) if physics else None
            ev = {"physics_only": scores(Y, phys) if phys is not None else None,
                  "assimilated": scores(Y, np.concatenate(list(raw.values()))),
                  "assimilated_calibrated": scores(Y, np.concatenate(list(cal_p.values())))}
            use_cal = ev["assimilated_calibrated"]["log_loss"] < ev["assimilated"]["log_loss"]
            ev["calibration_used"] = bool(use_cal)
            ev["per_checkpoint_average_precision"] = {
                f"{s}@{k}": round(float(average_precision_score(y[(s, k)], cal_p[(s, k)] if use_cal
                                                                else raw[(s, k)])), 4)
                for (s, k) in loco if y[(s, k)].any()}
            evaluation[col] = ev
            if use_cal:
                calibrators[name] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
                    np.concatenate(list(raw.values())), Y)
            best = ev["assimilated_calibrated" if use_cal else "assimilated"]
            log(f"      {col:15s} AP {ev['physics_only']['average_precision'] if phys is not None else '-'}"
                f" (physics) -> {best['average_precision']} (with sensors)   "
                f"log loss {ev['physics_only']['log_loss'] if phys is not None else '-'} -> {best['log_loss']}")
        R["blackout_validation"] = {"method": "CAL01, each checkpoint predicted with a sensor model "
                                              "and calibration fitted on the other 4 checkpoints",
                                    "cells": "burnable cells only", "targets": evaluation}

        # sensor reliability (all CAL labels)
        lab = pd.concat([labelled_packets(ds, s, cps[s]) for s in cal])
        fc.sensors = SensorModel().fit(lab.value, lab.source_id, lab.state)
        rel = {}
        for src, g in lab.groupby("source_id"):
            b = g[g.state != 2]
            rel[src] = {"labelled_readings": int(len(g)),
                        "burning_vs_unburned_auc": round(float(roc_auc_score(b.state == 1, b.value)), 4)
                        if (b.state == 1).any() else None,
                        "false_hot_rate": round(float((g[g.state == 0].value > 0.5).mean()), 4)}
        th = ds.thermal
        cov = th.groupby(["scenario_id", th.event_step // 6 * 6, "source_id"]).size().unstack(fill_value=0)
        drops = {}
        for (s, k), row_ in cov.iterrows():
            for src, n in row_.items():
                typical = cov.xs(s, level=0)[src].median()
                if n < 0.5 * typical:
                    drops.setdefault(s, []).append(f"{src} steps {k}-{k + 5}: {n} packets (usual {int(typical)})")
        both = th[th.source_id.isin(["DRONE_A", "DRONE_B"])].pivot_table(
            index=["scenario_id", "event_step", "row", "col"], columns="source_id", values="value", aggfunc="mean").dropna()
        R["sensors"] = {"reliability_on_CAL01": rel, "coverage_drops": drops,
                        "drone_conflicts": {"cells_seen_by_both": int(len(both)),
                                            "disagree_hot_vs_cold": int(((both.max(axis=1) > 0.5) & (both.min(axis=1) < 0.3)).sum())}}

        # predictions for every scenario / checkpoint
        rows = []
        for s in ds.scenarios.scenario_id:
            for k in cps.get(s, []):
                o = fc.forecast(s, k)
                for name, _, _ in TARGETS:
                    if name in calibrators:
                        o[name] = calibrators[name].predict(o[name].ravel()).reshape(o[name].shape)
                    o[name] = np.where(ds.burnable, o[name], 0.0)
                maps[(s, k)] = coherent(o)
                rr, cc = np.mgrid[0:ds.H, 0:ds.W]
                df = pd.DataFrame({"scenario_id": s, "cutoff_step": k,
                                   "cell_id": [ds.cell_id(r, c) for r, c in zip(rr.ravel(), cc.ravel())]})
                for name, _, col in TARGETS:
                    df[col] = o[name].ravel().round(5)
                df["burnable"] = ds.burnable.ravel().astype(int)
                rows.append(df)
        pred = pd.concat(rows).sort_values(["scenario_id", "cutoff_step", "cell_id"])
        pred.to_csv(out_dir / "blackout_predictions.csv", index=False)
        R["blackout_outputs"] = {"predictions_csv": "blackout_predictions.csv",
                                 "rows": int(len(pred)),
                                 "columns_are_probabilities": [c for _, _, c in TARGETS],
                                 "expected_counts": {f"{s}@{k}": {c: round(float(maps[(s, k)][n].sum()), 1)
                                                                  for n, _, c in TARGETS}
                                                     for s, k in maps}}
        R["stages"]["blackout"] = "PASSED"
    except Exception as exc:
        fail("blackout", exc)

    # ---- 5. checkpoint dispatch -----------------------------------------------
    log("[5/6] Blackout: 60-minute unit plans at every checkpoint (under uncertainty) ...")
    try:
        plans, rows = {}, []
        for (s, k), o in maps.items():
            ens = o["ensemble"]
            res = plan_checkpoint(ens, lambda st, s=s, k=k: fc.kernel_at(s, k, st), k, ds, BURN_TICKS,
                                  seed=k)
            plans[f"{s}@{k}"] = {n: {kk: v for kk, v in r.items() if kk != "plan"} for n, r in res.items()}
            for uid, cells in (res["optimized"]["plan"] or {}).items():
                rows.append({"scenario_id": s, "cutoff_step": k, "unit_id": uid,
                             "cells_to_treat": " ".join(ds.cell_id(r, c) for r, c in cells)})
            base, opt, none = (res[n]["expected_new_cells"] for n in ("baseline", "optimized", "none"))
            log(f"      {s} step {k}: expected new cells in 60 min  none {none}  baseline {base}  "
                f"optimized {opt}")
        pd.DataFrame(rows).to_csv(out_dir / "blackout_dispatch.csv", index=False)
        R["checkpoint_dispatch"] = plans
        R["stages"]["checkpoint_dispatch"] = "PASSED"
    except Exception as exc:
        fail("checkpoint_dispatch", exc)

    # ---- 6. containment comparison ---------------------------------------------
    log(f"[6/6] Containment: baseline vs optimized, {args.seeds} seeds per scenario ...")
    replay = {}
    try:
        comp = {}
        for _, row in ds.scenarios.iterrows():
            s = row.scenario_id
            ka = lambda st, s=s: fc.kernel_at(s, 10 ** 6, st)        # full weather, no cutoff
            runs = {st: [run_containment(ds, ka, row, st, seed, BURN_TICKS, record=seed == 0)
                         for seed in range(args.seeds)] for st in ("baseline", "optimized")}
            for st in runs:
                replay[(s, st)] = runs[st][0]
            summ = {}
            horizon_min = 72 * 10                                   # run_containment max_steps
            for st, rs in runs.items():
                ct = [r["containment_time_min"] for r in rs]
                # Fair containment time: a run never contained counts as the full horizon
                # (a lower bound on its true time), so failures are not dropped from the mean.
                ct_cens = [horizon_min if c is None else c for c in ct]
                summ[st] = {"mean_burned_area_ha": round(float(np.mean([r["burned_area_ha"] for r in rs])), 1),
                            "median_burned_area_ha": float(np.median([r["burned_area_ha"] for r in rs])),
                            "contained_runs": int(sum(c is not None for c in ct)),
                            "mean_containment_min_when_contained": round(float(np.mean([c for c in ct if c is not None])), 1)
                            if any(c is not None for c in ct) else None,
                            "mean_containment_min": round(float(np.mean(ct_cens)), 1),
                            "median_containment_min": float(np.median(ct_cens)),
                            "mean_unit_travel_km": round(float(np.mean([r["unit_travel_km"] for r in rs])), 2),
                            "mean_cells_treated": round(float(np.mean([r["cells_treated"] for r in rs])), 1),
                            "mean_refills": round(float(np.mean([r["refills"] for r in rs])), 2)}
            b, o = summ["baseline"], summ["optimized"]
            pct = lambda a, c: None if not a else round(100 * (a - c) / a, 1)
            both = [(x["containment_time_min"], y["containment_time_min"])
                    for x, y in zip(runs["baseline"], runs["optimized"])
                    if x["containment_time_min"] is not None and y["containment_time_min"] is not None]
            summ["paired_containment_both_contained"] = {
                "seeds": len(both),
                "baseline_mean_min": round(float(np.mean([p[0] for p in both])), 1) if both else None,
                "optimized_mean_min": round(float(np.mean([p[1] for p in both])), 1) if both else None}
            summ["improvement_pct"] = {
                "burned_area": pct(b["mean_burned_area_ha"], o["mean_burned_area_ha"]),
                "containment_time": pct(b["mean_containment_min"], o["mean_containment_min"]),
                "unit_travel": pct(b["mean_unit_travel_km"], o["mean_unit_travel_km"]),
                "cells_treated": pct(b["mean_cells_treated"], o["mean_cells_treated"]),
                "seeds_optimized_better": int(sum(x["burned_area_ha"] < y["burned_area_ha"]
                                                  for x, y in zip(runs["optimized"], runs["baseline"]))),
                "seeds_tied": int(sum(x["burned_area_ha"] == y["burned_area_ha"]
                                      for x, y in zip(runs["optimized"], runs["baseline"]))),
                "seeds_optimized_worse": int(sum(x["burned_area_ha"] > y["burned_area_ha"]
                                                 for x, y in zip(runs["optimized"], runs["baseline"]))),
                "max_loss_ha": float(max([0.0] + [x["burned_area_ha"] - y["burned_area_ha"]
                                                  for x, y in zip(runs["optimized"], runs["baseline"])]))}
            comp[s] = summ
            log(f"      {s}: burned {b['mean_burned_area_ha']} -> {o['mean_burned_area_ha']} ha  "
                f"contained {b['contained_runs']}/{args.seeds} -> {o['contained_runs']}/{args.seeds}  "
                f"containment {b['mean_containment_min']} -> {o['mean_containment_min']} min  "
                f"travel {b['mean_unit_travel_km']} -> {o['mean_unit_travel_km']} km  "
                f"cells treated {b['mean_cells_treated']} -> {o['mean_cells_treated']}")
        R["containment"] = comp
        R["stages"]["containment"] = "PASSED"
    except Exception as exc:
        fail("containment", exc)

    # ---- maps for the dashboard -----------------------------------------------
    try:
        arrays = {"elevation": ds.elevation, "fuel": ds.fuel, "moisture": ds.moisture,
                  "burnable": ds.burnable}
        for (s, k), o in maps.items():
            for name, _, _ in TARGETS:
                arrays[f"{s}|{k}|{name}"] = o[name].astype(np.float32)
            if (s, k) in ds.truth:
                for key in ("burning", "affected", "new3", "new6"):
                    arrays[f"{s}|{k}|truth_{key}"] = ds.truth[(s, k)][key]
            th = ds.thermal[(ds.thermal.scenario_id == s) & (ds.thermal.available_step <= k)
                            & (ds.thermal.event_step > k - 6)]
            obs = np.full((ds.H, ds.W), np.nan, np.float32)
            last = th.sort_values("event_step").groupby(["row", "col"]).value.last()
            obs[last.index.get_level_values(0), last.index.get_level_values(1)] = last.values
            arrays[f"{s}|{k}|latest_reading"] = obs
        for (s, st), r in replay.items():
            arrays[f"replay|{s}|{st}|frames"] = np.array(r["frames"], np.int8)
            arrays[f"replay|{s}|{st}|units"] = np.array([[(p[1], p[2]) for p in f] for f in r["positions"]], np.int16)
        np.savez_compressed(out_dir / "ooty_maps.npz", **arrays)
    except Exception as exc:
        fail("maps", exc)

    R["status"] = "SUCCESS" if not R["errors"] else "PARTIAL_FAILURE"
    save()
    log("=" * 70)
    log(f"STATUS: {R['status']}  " + "  ".join(f"{k}={v}" for k, v in R["stages"].items())
        + f"  ({R['runtime_s']}s)")
    log(f"Outputs in {out_dir.resolve()}")
    return 0 if not R["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
