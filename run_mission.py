"""Ooty Hacks 2026 - Mission 01: The Fireline.  Round 1 automated entry point.

    python run_mission.py --input data --output results

Pipeline (each stage is isolated, so one failing stage never crashes the run):
    1. data_pipeline.load_and_clean   every *.csv in --input, classified by columns
                                      (or one fire from a .tfrecord file, see --sample)
    2. predictor.train_and_predict    Random Forest risk map (or heuristic fallback)
    3. optimizer.compare_strategies   Baseline vs Optimized dispatch, SAME seed/ignition/fleet
    4. write <output>/results.json    machine-readable summary

Offline only: no network calls, no hardcoded input filenames.
Exit code 0 = every stage passed; 1 = a stage failed (results.json is still written).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Make sibling modules importable however the script is launched.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from convert_tfrecord import find_tfrecords, load_sample, write_csvs  # noqa: E402
from data_pipeline import GRID_SIZE, load_and_clean  # noqa: E402
from optimizer import (DEFAULT_IGNITION, DEFAULT_MAX_TICKS, DEFAULT_SEED,  # noqa: E402
                       compare_strategies, evaluate_over_seeds, make_fleet)
from predictor import top_risk_cells, train_and_predict  # noqa: E402
from simulator import REQUIRED_FIELDS, SimParams, WildfireSimulator  # noqa: E402

# Neutral values used only if an unseen dataset lacks a field the simulator needs.
FIELD_DEFAULTS = {"elevation": 0.0, "vegetation_density": 0.5, "moisture": 0.3,
                  "wind_speed": 0.0, "wind_direction": 0.0}

METRIC_KEYS = ("total_burned_cells", "total_burned_hectares", "containment_time_minutes",
               "active_burning_cells", "ticks_elapsed", "total_unit_travel_distance_km",
               "total_resources_used")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def log(msg: str) -> None:
    print(msg, flush=True)


def to_jsonable(obj):
    """Recursively convert numpy/odd types to strict-JSON-safe Python values."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if obj is None or isinstance(obj, (str, int)):
        return obj
    return str(obj)


def _r(v, nd=2):
    return None if v is None else round(float(v), nd)


def ensure_required_fields(arrays: dict, summary: dict, shape: tuple) -> dict:
    """Fill any simulator field missing from an unseen dataset with a neutral constant."""
    for key in REQUIRED_FIELDS:
        if key not in arrays:
            arrays[key] = np.full(shape, FIELD_DEFAULTS[key], dtype=float)
            summary.setdefault("warnings", []).append(
                f"Field '{key}' not found in input; filled with neutral default "
                f"{FIELD_DEFAULTS[key]}.")
    return arrays


def resolve_ignition(arrays: dict, requested: tuple, sim_params: SimParams) -> tuple:
    """Return (ignition_cell, note). Falls back to the nearest ignitable cell if the
    requested one is outside the grid or too wet to burn."""
    sim = WildfireSimulator(arrays, seed=0, params=sim_params)
    r, c = requested
    if 0 <= r < sim.shape[0] and 0 <= c < sim.shape[1] and sim.ignite(r, c):
        return (r, c), None
    alt = sim.nearest_ignitable_cell(r, c)
    if alt is None:
        raise ValueError("no ignitable (UNBURNED) cell anywhere on the grid")
    return alt, f"requested ignition {requested} not ignitable; using nearest ignitable cell {alt}"


def metric_block(m: dict | None) -> dict | None:
    if m is None:
        return None
    out = {k: m.get(k) for k in METRIC_KEYS}
    out["total_unit_travel_distance_km"] = _r(out["total_unit_travel_distance_km"], 3)
    out["actions_on_burning_cells"] = m.get("actions_on_burning_cells")
    out["actions_on_unburned_cells"] = m.get("actions_on_unburned_cells")
    out["fire_contained"] = m.get("containment_time_minutes") is not None
    return out


def improvement_block(base: dict, opt: dict, imp: dict) -> dict:
    def delta(key):
        b, o = base.get(key), opt.get(key)
        return None if (b is None or o is None) else o - b
    pct = {k: _r(v) for k, v in imp.items() if k.endswith("_pct")}
    return {
        "burned_area_reduction_pct": pct.get("burned_area_reduction_pct"),
        "containment_time_reduction_pct": pct.get("containment_time_reduction_pct"),
        "travel_distance_reduction_pct": pct.get("travel_distance_reduction_pct"),
        "resources_used_reduction_pct": pct.get("resources_used_reduction_pct"),
        "active_burning_cells_reduction_pct": pct.get("active_burning_cells_reduction_pct"),
        "ticks_elapsed_reduction_pct": pct.get("ticks_elapsed_reduction_pct"),
        "burned_hectares_saved": _r(imp.get("burned_hectares_saved")),
        "burned_cells_saved": base["total_burned_cells"] - opt["total_burned_cells"],
        "containment_time_saved_minutes": (None if delta("containment_time_minutes") is None
                                           else -delta("containment_time_minutes")),
        "travel_distance_delta_km": _r(delta("total_unit_travel_distance_km"), 3),
        "resources_used_delta": delta("total_resources_used"),
        "sign_convention": ("*_reduction_pct / *_saved: positive = optimized better (lower). "
                            "*_delta: optimized minus baseline (negative = optimized used less). "
                            "None = not computable (e.g. a fire was never contained, or baseline is 0)."),
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Mission 01: The Fireline - end-to-end evaluator run")
    p.add_argument("--input", default="data", help="folder with input CSVs, or a .tfrecord file (default: data)")
    p.add_argument("--sample", type=int, default=None,
                   help="which fire to use from a .tfrecord file (default: the largest clean one)")
    p.add_argument("--output", default="results", help="folder for results.json (default: results)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed shared by both strategies")
    p.add_argument("--ignition", type=int, nargs=2, metavar=("ROW", "COL"), default=None,
                   help=f"ignition cell (default {DEFAULT_IGNITION}, clamped to the grid)")
    p.add_argument("--max-ticks", type=int, default=DEFAULT_MAX_TICKS, help="ticks of 10 min (default 120 = 20 h)")
    p.add_argument("--units", type=int, default=6, help="fleet size (default 6)")
    p.add_argument("--grid-size", type=int, default=GRID_SIZE, help="grid edge length in cells (default 64)")
    p.add_argument("--robustness-seeds", type=int, default=20,
                   help="extra seeds for a robustness check (0 to skip)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    # The organiser datasets (terrain.csv, thermal_packets.csv, ...) have their own pipeline,
    # which also covers the Blackout bonus mission.
    from ooty_data import is_ooty_folder
    if is_ooty_folder(args.input):
        from ooty_mission import main as ooty_main
        return ooty_main(["--input", str(args.input), "--output", str(args.output),
                          "--seeds", str(args.robustness_seeds or 20)])
    t_start = time.perf_counter()
    in_dir, out_dir = Path(args.input), Path(args.output)
    sim_params = SimParams()

    results: dict = {
        "mission": "Ooty Hacks 2026 - Mission 01: The Fireline",
        "status": "running",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {"input_dir": str(in_dir), "output_dir": str(out_dir), "seed": args.seed,
                   "max_ticks": args.max_ticks, "tick_minutes": sim_params.tick_minutes,
                   "cell_size_m": sim_params.cell_size_m, "grid_size": args.grid_size,
                   "fleet_size": args.units, "ignition_requested": None, "ignition_used": None},
        "stages": {},
        "data_quality_summary": None,
        "predictor_metrics": None,
        "baseline_metrics": None,
        "optimized_metrics": None,
        "improvement_pct": None,
        "robustness": None,
        "errors": [],
    }

    def stage_fail(name: str, exc: Exception):
        results["stages"][name] = "FAILED"
        results["errors"].append({"stage": name, "error": f"{type(exc).__name__}: {exc}",
                                  "traceback": traceback.format_exc(limit=3)})
        log(f"      FAILED: {type(exc).__name__}: {exc}")

    log("=" * 64)
    log("MISSION 01: THE FIRELINE  |  automated run")
    log(f"input={in_dir}  output={out_dir}  seed={args.seed}  max_ticks={args.max_ticks}")
    log("=" * 64)

    # ---- 1. Data pipeline -------------------------------------------------
    arrays = None
    log("[1/4] Data pipeline: loading and cleaning CSVs ...")
    try:
        records = find_tfrecords(in_dir)
        if records:
            index, sample = load_sample(records[0], args.sample)
            with tempfile.TemporaryDirectory() as tmp:
                fire_start = write_csvs(sample, Path(tmp))
                arrays, dq = load_and_clean(tmp, grid_size=args.grid_size)
            dq["files_loaded"] = [f"{records[0].name} (sample {index})"]
            if len(records) > 1:
                dq["warnings"].append(f"{len(records)} .tfrecord files found; only {records[0].name} was used.")
            if args.ignition is None:
                args.ignition = fire_start
            results["config"]["tfrecord_sample"] = index
        else:
            arrays, dq = load_and_clean(in_dir, grid_size=args.grid_size)
        shape = (args.grid_size, args.grid_size)
        arrays = ensure_required_fields(arrays, dq, shape)
        results["data_quality_summary"] = {
            "files_loaded": dq["files_loaded"],
            "files_skipped": dq["files_skipped"],
            "columns_skipped": dq["columns_skipped"],
            "missing_values_fixed": dq["missing_values_fixed"],
            "duplicates_removed": dq["duplicates_removed"],
            "invalid_rows_dropped": dq["invalid_rows_dropped"],
            "values_clipped": dq["values_clipped"],
            "warnings": dq["warnings"],
            "fields_available": sorted(arrays.keys()),
        }
        results["stages"]["data_pipeline"] = "PASSED"
        log(f"      files loaded: {', '.join(dq['files_loaded']) or 'none'}")
        if dq["files_skipped"]:
            log(f"      files skipped: {dq['files_skipped']}")
        log(f"      missing fixed={dq['missing_values_fixed']['total']}  "
            f"duplicates removed={dq['duplicates_removed']['total']}  "
            f"invalid rows={dq['invalid_rows_dropped']['total']}  "
            f"clipped={dq['values_clipped']['total']}")
        for w in dq["warnings"]:
            log(f"      warning: {w}")
        log("      PASSED")
    except Exception as exc:
        stage_fail("data_pipeline", exc)

    # ---- 2. Predictor -----------------------------------------------------
    risk_map = None
    log("[2/4] Predictor: training Random Forest risk model ...")
    if arrays is None:
        results["stages"]["predictor"] = "SKIPPED (no data)"
        log("      SKIPPED (no data)")
    else:
        try:
            risk_map, pm = train_and_predict(arrays, cell_size_m=sim_params.cell_size_m)
            top = [{"row": r, "col": c, "x": c, "y": r, "risk": round(s, 4)}
                   for r, c, s in top_risk_cells(risk_map, 5)]
            results["predictor_metrics"] = {
                "model": pm["model"],
                "trained": pm["trained"],
                "fallback_reason": pm["fallback_reason"],
                "target_used": pm["target_used"],
                "n_cells": pm["n_cells"], "n_positive": pm["n_positive"],
                "positive_rate": _r(pm["positive_rate"], 4),
                "n_train": pm["n_train"], "n_test": pm["n_test"],
                "accuracy": _r(pm["accuracy"], 4),
                "majority_class_baseline_accuracy": _r(pm["majority_baseline_accuracy"], 4),
                "roc_auc": _r(pm["roc_auc"], 4),
                "roc_auc_note": pm["roc_auc_note"],
                "feature_importances": pm["feature_importance"],
                "top_5_risk_coordinates": top,
                "coordinate_convention": "row = y (0 = north edge), col = x (0 = west edge)",
            }
            results["stages"]["predictor"] = "PASSED"
            if pm["trained"]:
                log(f"      target={pm['target_used']}  positives={pm['n_positive']}/{pm['n_cells']}")
                roc = pm["roc_auc"]
                roc_txt = "n/a" if roc is None else f"{roc:.3f}"
                log(f"      accuracy={pm['accuracy']:.3f}  majority baseline="
                    f"{pm['majority_baseline_accuracy']:.3f}  ROC-AUC={roc_txt}")
            else:
                log(f"      heuristic fallback: {pm['fallback_reason']}")
            log(f"      top risk cell (row, col): ({top[0]['row']}, {top[0]['col']})  risk={top[0]['risk']}")
            log("      PASSED")
        except Exception as exc:
            stage_fail("predictor", exc)
            log("      continuing: optimizer will run without a risk map")

    # ---- 3. Optimizer -----------------------------------------------------
    log("[3/4] Optimizer: Baseline vs Optimized dispatch (same seed, ignition, fleet) ...")
    if arrays is None:
        results["stages"]["optimizer"] = "SKIPPED (no data)"
        log("      SKIPPED (no data)")
    else:
        try:
            shape = arrays["elevation"].shape
            requested = tuple(args.ignition) if args.ignition else (
                DEFAULT_IGNITION if shape == (GRID_SIZE, GRID_SIZE) else (shape[0] // 2, shape[1] // 2))
            ignition, note = resolve_ignition(arrays, requested, sim_params)
            results["config"]["ignition_requested"] = list(requested)
            results["config"]["ignition_used"] = list(ignition)
            if note:
                results["config"]["ignition_note"] = note
                log(f"      note: {note}")
            fleet = make_fleet(shape, n_units=max(1, args.units))
            results["config"]["fleet"] = {"units": len(fleet), "speed_cells_per_tick": fleet[0].speed,
                                          "capacity_actions": fleet[0].capacity,
                                          "cooldown_ticks": fleet[0].cooldown_ticks}

            res = compare_strategies(arrays, risk_map, seed=args.seed, ignition=ignition,
                                     max_ticks=args.max_ticks, fleet=fleet, sim_params=sim_params)
            b, o = res["baseline"], res["optimized"]
            results["baseline_metrics"] = metric_block(b)
            results["optimized_metrics"] = metric_block(o)
            results["improvement_pct"] = improvement_block(b, o, res["improvement"])
            results["stages"]["optimizer"] = "PASSED"
            imp = results["improvement_pct"]
            log(f"      ignition={ignition}  units={len(fleet)}")
            log(f"      baseline : {b['total_burned_hectares']:.0f} ha, containment "
                f"{b['containment_time_minutes']} min, travel {b['total_unit_travel_distance_km']:.1f} km, "
                f"{b['total_resources_used']} actions")
            log(f"      optimized: {o['total_burned_hectares']:.0f} ha, containment "
                f"{o['containment_time_minutes']} min, travel {o['total_unit_travel_distance_km']:.1f} km, "
                f"{o['total_resources_used']} actions")
            log(f"      burned area reduction: {imp['burned_area_reduction_pct']}%  "
                f"(hectares saved {imp['burned_hectares_saved']})")
            log("      PASSED")
        except Exception as exc:
            stage_fail("optimizer", exc)

        # Optional robustness check over several seeds (never fails the run).
        if results["stages"].get("optimizer") == "PASSED" and args.robustness_seeds > 0:
            try:
                rob = evaluate_over_seeds(arrays, risk_map, seeds=range(args.robustness_seeds),
                                          ignition=ignition, max_ticks=args.max_ticks,
                                          fleet=fleet, sim_params=sim_params)
                results["robustness"] = {k: (_r(v) if isinstance(v, float) else v) for k, v in rob.items()}
                log(f"      robustness over {rob['n_seeds']} seeds: optimized better in "
                    f"{rob['optimized_better']}, tied {rob['tied']}, worse {rob['optimized_worse']}  "
                    f"(mean reduction {results['robustness']['mean_burned_area_reduction_pct']}%)")
            except Exception as exc:
                results["robustness"] = {"error": f"{type(exc).__name__}: {exc}"}

    # ---- 4. Write results -------------------------------------------------
    log("[4/4] Writing results.json ...")
    required = ("data_pipeline", "predictor", "optimizer")
    all_ok = all(results["stages"].get(s) == "PASSED" for s in required)
    results["status"] = "success" if all_ok else "partial_failure"
    results["runtime_seconds"] = round(time.perf_counter() - t_start, 2)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(to_jsonable(results), indent=2, allow_nan=False)
        tmp = out_dir / "results.json.tmp"
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, out_dir / "results.json")
        log(f"      wrote {out_dir / 'results.json'}")
        log("      PASSED")
    except Exception as exc:
        log(f"      FAILED to write results.json: {type(exc).__name__}: {exc}")
        return 1

    log("=" * 64)
    log(f"STATUS: {results['status'].upper()}  "
        + "  ".join(f"{s}={results['stages'].get(s, 'n/a')}" for s in required)
        + f"  ({results['runtime_seconds']}s)")
    log("=" * 64)
    return 0 if all_ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
