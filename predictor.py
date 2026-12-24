"""Ignition / burn risk predictor (scikit-learn, CPU-only, runs in about a second).

    from predictor import train_and_predict
    risk_map, metrics = train_and_predict(arrays)   # arrays from data_pipeline

Every grid cell becomes one sample with 7 features:
    elevation, slope (degrees, from the elevation gradient), vegetation_density,
    moisture, wind_speed, sin(wind_direction), cos(wind_direction)

Label (binary, per cell), chosen by `target`:
    "burned"   : burned_count > 0
    "ignition" : ignition_count > 0 or burned_count > 0   (the broader label)
    "auto"     : "burned" if it has enough positives, else "ignition" if that does,
                 else NO model is trained (see fallback below). Default.

Safe fallback: if neither label has at least `min_positives` positive AND negative
cells (or training fails), nothing is trained. `risk_map` is then a simple
fuel-dryness score, vegetation_density * (1 - moisture), and `metrics` says so
(`trained=False`, `fallback_reason=...`). Training therefore never crashes on sparse
or unseen data.

Output `risk_map` is (rows, cols), float in [0, 1], indexed [row, col] like the
simulator. With a trained model it is the Random Forest's predicted probability that
a cell is positive: roughly calibrated to the historical base rate (so it is small
when positives are rare), best read as a ranking of cells.
"""

from __future__ import annotations

import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURE_FIELDS = ("elevation", "vegetation_density", "moisture",
                  "wind_speed", "wind_direction")
FEATURE_NAMES = ["elevation", "slope", "vegetation_density", "moisture",
                 "wind_speed", "wind_dir_sin", "wind_dir_cos"]
TARGETS = ("auto", "burned", "ignition")


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------
def _fill_nonfinite(a: np.ndarray) -> tuple[np.ndarray, int]:
    """Replace NaN/inf with the median of the finite values (0 if there are none)."""
    bad = ~np.isfinite(a)
    n_bad = int(bad.sum())
    if n_bad == 0:
        return a, 0
    median = float(np.median(a[~bad])) if n_bad < a.size else 0.0
    return np.where(bad, median, a), n_bad


def _validate(arrays: dict) -> tuple[dict, tuple, int]:
    missing = [k for k in FEATURE_FIELDS if k not in arrays]
    if missing:
        raise KeyError(f"arrays is missing required key(s): {missing}")

    grids = {k: np.asarray(arrays[k], dtype=float) for k in FEATURE_FIELDS}
    shape = grids["elevation"].shape
    if len(shape) != 2 or any(g.shape != shape for g in grids.values()):
        raise ValueError("feature arrays must be 2-D and all the same shape, got "
                         f"{ {k: g.shape for k, g in grids.items()} }")

    filled = 0
    for k in FEATURE_FIELDS:
        grids[k], n = _fill_nonfinite(grids[k])
        filled += n

    # Historical counts are optional: absent/NaN counts mean "no recorded events".
    for k in ("ignition_count", "burned_count"):
        a = np.asarray(arrays[k], dtype=float) if k in arrays else np.zeros(shape)
        if a.shape != shape:
            raise ValueError(f"{k} has shape {a.shape}, expected {shape}")
        grids[k] = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return grids, shape, filled


def _engineer_features(grids: dict, cell_size_m: float) -> np.ndarray:
    """(n_cells, 7) feature matrix; row i is cell (i // cols, i % cols)."""
    elev = grids["elevation"]
    if min(elev.shape) >= 2:
        d_row, d_col = np.gradient(elev, cell_size_m)      # metres rise per metre run
        slope = np.degrees(np.arctan(np.hypot(d_row, d_col)))
    else:
        slope = np.zeros_like(elev)
    rad = np.radians(grids["wind_direction"])
    columns = [elev, slope, grids["vegetation_density"], grids["moisture"],
               grids["wind_speed"], np.sin(rad), np.cos(rad)]
    return np.column_stack([c.ravel() for c in columns])


# --------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------
def _label(grids: dict, which: str) -> np.ndarray:
    burned = grids["burned_count"] > 0
    return burned if which == "burned" else (grids["ignition_count"] > 0) | burned


def _choose_target(grids: dict, target: str, min_positives: int):
    """Return (name, y, None) for the first usable label, else (None, None, reason)."""
    tried = []
    for name in (("burned", "ignition") if target == "auto" else (target,)):
        y = _label(grids, name).ravel()
        pos = int(y.sum())
        neg = y.size - pos
        if pos >= min_positives and neg >= min_positives:
            return name, y.astype(int), None
        tried.append(f"{name}: {pos} positive / {neg} negative")
    return None, None, (f"too few samples of one class (need >= {min_positives} of each; "
                        + "; ".join(tried) + ")")


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def train_and_predict(arrays: dict, *, target: str = "auto", min_positives: int = 10,
                      cell_size_m: float = 100.0, test_size: float = 0.25,
                      random_state: int = 42) -> tuple[np.ndarray, dict]:
    """Train a Random Forest on historical outcomes and return (risk_map, metrics).

    arrays: dict of 2-D arrays (elevation, vegetation_density, moisture, wind_speed,
            wind_direction required; ignition_count, burned_count optional).
    Metrics are measured on a stratified 25% hold-out; the model used for `risk_map`
    is then refit on all cells (so historical-event cells are in-sample).
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    grids, shape, filled = _validate(arrays)
    n_cells = int(np.prod(shape))

    metrics = {
        "model": None, "trained": False, "fallback_reason": None,
        "target_used": None, "n_cells": n_cells, "n_positive": None,
        "positive_rate": None, "n_train": None, "n_test": None,
        "accuracy": None, "majority_baseline_accuracy": None, "roc_auc": None,
        "roc_auc_note": None, "feature_importance": None,
        "nonfinite_inputs_filled": filled,
    }

    def fallback(reason: str):
        dryness = np.clip(grids["vegetation_density"], 0, 1) * (1 - np.clip(grids["moisture"], 0, 1))
        metrics.update(model="heuristic: vegetation_density * (1 - moisture)",
                       trained=False, fallback_reason=reason)
        return np.clip(dryness, 0.0, 1.0), metrics

    name, y, reason = _choose_target(grids, target, min_positives)
    if name is None:
        return fallback(reason)

    X = _engineer_features(grids, cell_size_m)

    def new_model():
        # min_samples_leaf smooths the probabilities; no class weights, so the
        # output stays a probability rather than an inflated "balanced" score.
        return RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                      n_jobs=-1, random_state=random_state)
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y)
        model = new_model().fit(X_tr, y_tr)
        accuracy = float(accuracy_score(y_te, model.predict(X_te)))
        baseline = float(max(y_te.mean(), 1 - y_te.mean()))
        roc, roc_note = None, None
        if len(np.unique(y_te)) == 2:
            pos_col = list(model.classes_).index(1)
            roc = float(roc_auc_score(y_te, model.predict_proba(X_te)[:, pos_col]))
        else:
            roc_note = "hold-out set has only one class"

        final = new_model().fit(X, y)                    # refit on every cell
        risk = final.predict_proba(X)[:, list(final.classes_).index(1)]
    except ValueError as exc:                            # e.g. split impossible on tiny grids
        return fallback(f"training failed: {exc}")

    importance = sorted(zip(FEATURE_NAMES, final.feature_importances_),
                        key=lambda kv: -kv[1])
    metrics.update(
        model="RandomForestClassifier(n_estimators=100, min_samples_leaf=5)",
        trained=True, target_used=f"{name}: " + ("burned_count > 0" if name == "burned"
                                                  else "ignition_count > 0 or burned_count > 0"),
        n_positive=int(y.sum()), positive_rate=float(y.mean()),
        n_train=int(len(y_tr)), n_test=int(len(y_te)),
        accuracy=accuracy, majority_baseline_accuracy=baseline,
        roc_auc=roc, roc_auc_note=roc_note,
        feature_importance={k: round(float(v), 4) for k, v in importance})
    return np.clip(risk, 0.0, 1.0).reshape(shape), metrics


def top_risk_cells(risk_map: np.ndarray, k: int = 5) -> list[tuple[int, int, float]]:
    """The k highest-risk cells as (row, col, risk), highest first (ties: row-major order)."""
    order = np.argsort(-risk_map.ravel(), kind="stable")[:k]
    return [(int(i // risk_map.shape[1]), int(i % risk_map.shape[1]),
             float(risk_map.ravel()[i])) for i in order]


if __name__ == "__main__":
    from data_pipeline import load_and_clean

    folder = sys.argv[1] if len(sys.argv) > 1 else "data"
    arrays, _ = load_and_clean(folder)

    t0 = time.perf_counter()
    risk_map, metrics = train_and_predict(arrays)
    elapsed = time.perf_counter() - t0

    print("=" * 50)
    print("RISK PREDICTOR")
    print("=" * 50)
    print(f"Model        : {metrics['model']}")
    print(f"Trained      : {metrics['trained']}   ({elapsed:.2f}s)")
    if metrics["fallback_reason"]:
        print(f"Fallback     : {metrics['fallback_reason']}")
    else:
        print(f"Target       : {metrics['target_used']}")
        print(f"Positives    : {metrics['n_positive']} of {metrics['n_cells']} cells "
              f"({metrics['positive_rate']:.1%})   train/test = {metrics['n_train']}/{metrics['n_test']}")
        print("\nValidation (25% hold-out)")
        print(f"  accuracy                   {metrics['accuracy']:.3f}")
        print(f"  majority-class baseline    {metrics['majority_baseline_accuracy']:.3f}")
        roc = metrics["roc_auc"]
        print(f"  ROC-AUC                    {'n/a (' + str(metrics['roc_auc_note']) + ')' if roc is None else f'{roc:.3f}'}")
        print("\nFeature importance")
        for name, value in metrics["feature_importance"].items():
            print(f"  {name:20s} {value:.3f}")

    print(f"\nrisk_map {risk_map.shape}: min={risk_map.min():.4f}  "
          f"max={risk_map.max():.4f}  mean={risk_map.mean():.4f}")
    print("\nTop 5 highest-risk cells (row, col):")
    for rank, (r, c, score) in enumerate(top_risk_cells(risk_map, 5), start=1):
        print(f"  {rank}. ({r:2d}, {c:2d})  risk={score:.4f}")
