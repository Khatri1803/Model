"""Load and clean gridded wildfire data.

Usage:
    from data_pipeline import load_and_clean
    clean_data, data_quality_summary = load_and_clean("data/")

How it works (no dataset-specific logic):
  * Every *.csv in the folder is loaded. Files are classified by their
    COLUMNS, not their names:
      - has x, y and a `burned` column  -> historical ignition events
      - has x, y and any other columns  -> grid table (one array per column)
  * Known fields (see FIELD_SPECS) get valid ranges. Unknown numeric columns
    are still loaded, de-duplicated and gap-filled, just not range-clipped.
  * Grid values are placed on a (grid_size x grid_size) array indexed [y, x].

Returned arrays (all grid_size x grid_size):
  one per grid column (elevation, vegetation_density, ...), plus
  ignition_count and burned_count built from the historical ignition events.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_INPUT_DIR = "data"
GRID_SIZE = 64
COORD_COLUMNS = ("x", "y")
EVENT_COLUMN = "burned"

# Valid ranges per known column name. Edit/extend freely.
#   min / max : clip bounds (None = unbounded on that side)
#   circular  : wrap values into [0, circular) instead of clipping (angles)
FIELD_SPECS = {
    "elevation": {"min": 0.0, "max": 500.0},
    "vegetation_density": {"min": 0.0, "max": 1.0},
    "moisture": {"min": 0.0, "max": 1.0},
    "wind_speed": {"min": 0.0, "max": None},
    "wind_direction": {"circular": 360.0},
}


# --------------------------------------------------------------------------
# Summary helpers
# --------------------------------------------------------------------------
def _new_summary(input_dir: Path, grid_size: int) -> dict:
    return {
        "input_dir": str(input_dir),
        "grid_size": grid_size,
        "files_loaded": [],
        "files_skipped": {},
        "columns_skipped": {},
        "warnings": [],
        "missing_values_fixed": {"total": 0, "by_field": {}},
        "duplicates_removed": {"total": 0, "by_file": {}},
        "invalid_rows_dropped": {"total": 0, "by_file": {}},
        "values_clipped": {"total": 0, "by_field": {}},
    }


def _bump(summary: dict, section: str, key: str, n: int) -> None:
    if n <= 0:
        return
    bucket = "by_file" if "by_file" in summary[section] else "by_field"
    summary[section]["total"] += int(n)
    summary[section][bucket][key] = summary[section][bucket].get(key, 0) + int(n)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
# Alternative spellings for the coordinate columns (after lower-casing).
COORD_ALIASES = {"col": "x", "column": "x", "x_coord": "x", "grid_x": "x",
                 "row": "y", "y_coord": "y", "grid_y": "y"}


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = [str(c).replace("﻿", "").strip().lower().replace(" ", "_") for c in df.columns]
    if not set(COORD_COLUMNS).issubset(cols):
        cols = [COORD_ALIASES.get(c, c) if COORD_ALIASES.get(c, c) not in cols else c
                for c in cols]
    df.columns = cols
    return df.loc[:, ~df.columns.duplicated()]


def _read_csv_robust(path: Path) -> pd.DataFrame:
    """pd.read_csv with fallbacks for odd encodings and non-comma delimiters."""
    last_exc: Exception | None = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            df = _normalise_columns(pd.read_csv(path, encoding=encoding))
            if not set(COORD_COLUMNS).issubset(df.columns):
                # maybe ';', tab or '|' separated: let pandas sniff the delimiter
                sniffed = _normalise_columns(
                    pd.read_csv(path, sep=None, engine="python", encoding=encoding))
                if set(COORD_COLUMNS).issubset(sniffed.columns):
                    df = sniffed
            return df
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
    raise last_exc if last_exc else ValueError("unreadable")


def _csv_files(folder: Path) -> list[Path]:
    """*.csv files (any case) in the folder; if none, look one level deeper."""
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".csv")
    if not files:
        files = sorted(p for p in folder.glob("*/*") if p.is_file() and p.suffix.lower() == ".csv")
    return files


def _read_tables(folder: Path, summary: dict) -> list[tuple[str, pd.DataFrame]]:
    """Read every CSV safely; skip (and record) files that can't be used."""
    tables = []
    for path in _csv_files(folder):
        try:
            df = _read_csv_robust(path)
        except Exception as exc:  # empty file, bad encoding, parse error...
            summary["files_skipped"][path.name] = f"unreadable ({exc})"
            continue

        if not set(COORD_COLUMNS).issubset(df.columns):
            summary["files_skipped"][path.name] = "missing x/y columns"
            continue
        if df.empty:
            summary["files_skipped"][path.name] = "no rows"
            continue

        tables.append((path.name, df))
    return tables


def _prepare_coords(df: pd.DataFrame, name: str, size: int, summary: dict) -> pd.DataFrame:
    """Coerce x/y to ints; drop rows with missing or out-of-bounds coordinates."""
    df = df.copy()
    for c in COORD_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce").round()
    ok = df[list(COORD_COLUMNS)].notna().all(axis=1)
    ok &= df["x"].between(0, size - 1) & df["y"].between(0, size - 1)
    _bump(summary, "invalid_rows_dropped", name, int((~ok).sum()))
    df = df[ok].copy()
    df[list(COORD_COLUMNS)] = df[list(COORD_COLUMNS)].astype(int)
    return df


# --------------------------------------------------------------------------
# Cleaning primitives
# --------------------------------------------------------------------------
def _neighbor_sums(values: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum and count of valid 8-neighbours for every cell."""
    v = np.pad(np.where(valid, values, 0.0), 1)
    m = np.pad(valid.astype(float), 1)
    h, w = values.shape
    sums = np.zeros((h, w))
    counts = np.zeros((h, w))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            sums += v[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            counts += m[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return sums, counts


def _fill_spatial(arr: np.ndarray) -> np.ndarray:
    """Fill NaNs with the mean of valid neighbours, repeating until none remain."""
    arr = arr.copy()
    if np.isnan(arr).all():
        return np.zeros_like(arr)
    while np.isnan(arr).any():
        valid = ~np.isnan(arr)
        sums, counts = _neighbor_sums(arr, valid)
        update = ~valid & (counts > 0)
        arr[update] = sums[update] / counts[update]
    return arr


def _fill_circular(arr: np.ndarray, period: float) -> np.ndarray:
    """Gap-fill angles via sin/cos so 359 and 1 average to 0, not 180."""
    rad = arr * (2 * np.pi / period)
    s, c = _fill_spatial(np.sin(rad)), _fill_spatial(np.cos(rad))
    return np.mod(np.arctan2(s, c) * (period / (2 * np.pi)), period)


def _clean_field(arr: np.ndarray, field: str, summary: dict) -> np.ndarray:
    """Clip/wrap to valid range, then fill gaps. Counts everything in summary."""
    spec = FIELD_SPECS.get(field, {})
    arr = np.where(np.isfinite(arr), arr, np.nan)  # +/-inf counts as missing

    missing = int(np.isnan(arr).sum())
    _bump(summary, "missing_values_fixed", field, missing)

    known = ~np.isnan(arr)
    period = spec.get("circular")
    if period:
        out_of_range = known & ((arr < 0) | (arr >= period))
        arr = np.where(known, np.mod(arr, period), np.nan)
    else:
        lo, hi = spec.get("min"), spec.get("max")
        out_of_range = np.zeros_like(known)
        if lo is not None:
            out_of_range |= known & (arr < lo)
        if hi is not None:
            out_of_range |= known & (arr > hi)
        arr = np.clip(arr, lo, hi)  # NaN stays NaN
    _bump(summary, "values_clipped", field, int(out_of_range.sum()))

    if missing:
        arr = _fill_circular(arr, period) if period else _fill_spatial(arr)
    return arr


# --------------------------------------------------------------------------
# Table handlers
# --------------------------------------------------------------------------
def _grid_table_to_arrays(name: str, df: pd.DataFrame, size: int, summary: dict) -> dict:
    """Turn one x/y/value-columns table into raw (still gappy) arrays."""
    before = len(df)
    df = df.drop_duplicates()
    df = _prepare_coords(df, name, size, summary)
    df = df.drop_duplicates(subset=list(COORD_COLUMNS), keep="first")  # repeated cells
    _bump(summary, "duplicates_removed", name,
          before - len(df) - summary["invalid_rows_dropped"]["by_file"].get(name, 0))

    arrays = {}
    for col in df.columns:
        if col in COORD_COLUMNS:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        if values.notna().sum() == 0:
            summary["columns_skipped"][f"{name}:{col}"] = "no numeric values"
            continue
        arr = np.full((size, size), np.nan)
        arr[df["y"].to_numpy(), df["x"].to_numpy()] = values.to_numpy(dtype=float)
        arrays[col] = arr
    return arrays


def _events_to_arrays(name: str, df: pd.DataFrame, size: int, summary: dict) -> dict:
    """Turn ignition events (x, y, burned) into per-cell count arrays."""
    before = len(df)
    df = df.drop_duplicates()
    df = _prepare_coords(df, name, size, summary)
    _bump(summary, "duplicates_removed", name,
          before - len(df) - summary["invalid_rows_dropped"]["by_file"].get(name, 0))

    raw = df[EVENT_COLUMN]
    if not pd.api.types.is_numeric_dtype(raw):  # accept true/false, yes/no style labels
        words = {"true": 1, "yes": 1, "y": 1, "t": 1, "false": 0, "no": 0, "n": 0, "f": 0}
        mapped = raw.astype(str).str.strip().str.lower().map(words)
        raw = mapped.where(mapped.notna(), raw)
    burned = pd.to_numeric(raw, errors="coerce")
    _bump(summary, "missing_values_fixed", EVENT_COLUMN, int(burned.isna().sum()))
    burned = burned.fillna(0)  # unknown outcome -> assume it did not burn
    clipped = int(((burned < 0) | (burned > 1)).sum())
    _bump(summary, "values_clipped", EVENT_COLUMN, clipped)
    burned = burned.clip(0, 1).round().astype(int)

    ignition_count = np.zeros((size, size))
    burned_count = np.zeros((size, size))
    ys, xs = df["y"].to_numpy(), df["x"].to_numpy()
    np.add.at(ignition_count, (ys, xs), 1)
    np.add.at(burned_count, (ys, xs), burned.to_numpy())
    return {"ignition_count": ignition_count, "burned_count": burned_count}


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def load_and_clean(input_dir: str | Path = DEFAULT_INPUT_DIR,
                   grid_size: int = GRID_SIZE) -> tuple[dict, dict]:
    """Load every CSV in `input_dir` and return (clean_data, data_quality_summary)."""
    folder = Path(input_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Input folder not found: {folder}")

    summary = _new_summary(folder, grid_size)
    raw_fields: dict[str, np.ndarray] = {}
    event_arrays: dict[str, np.ndarray] = {}

    for name, df in _read_tables(folder, summary):
        if EVENT_COLUMN in df.columns:
            arrays = _events_to_arrays(name, df, grid_size, summary)
            for key, arr in arrays.items():
                event_arrays[key] = event_arrays.get(key, 0) + arr
        else:
            arrays = _grid_table_to_arrays(name, df, grid_size, summary)
            for col, arr in arrays.items():
                # same field in several files: first file wins, later ones fill gaps
                raw_fields[col] = (np.where(np.isnan(raw_fields[col]), arr, raw_fields[col])
                                   if col in raw_fields else arr)
        summary["files_loaded"].append(name)

    if not raw_fields:
        raise ValueError(f"No usable grid data (x, y + value columns) found in {folder}")
    if not event_arrays:
        summary["warnings"].append("No historical ignition file found "
                                   "(needs x, y, burned columns).")

    clean = {f: _clean_field(arr, f, summary) for f, arr in raw_fields.items()}
    clean.update(event_arrays)

    for key, arr in clean.items():  # final safety checks
        assert arr.shape == (grid_size, grid_size), f"{key} has shape {arr.shape}"
        assert not np.isnan(arr).any(), f"{key} still contains NaN"
    return clean, summary


def print_summary(summary: dict) -> None:
    """Pretty-print the data_quality_summary dictionary."""
    print("=" * 50)
    print("DATA QUALITY SUMMARY")
    print("=" * 50)
    print(f"Input folder : {summary['input_dir']}   (grid {summary['grid_size']}x{summary['grid_size']})")
    print(f"Files loaded : {', '.join(summary['files_loaded']) or 'none'}")
    for fname, why in summary["files_skipped"].items():
        print(f"Skipped file : {fname} -> {why}")
    for col, why in summary["columns_skipped"].items():
        print(f"Skipped col  : {col} -> {why}")

    for title, section in (("Missing values fixed", "missing_values_fixed"),
                           ("Duplicate rows removed", "duplicates_removed"),
                           ("Invalid rows dropped", "invalid_rows_dropped"),
                           ("Out-of-range values clipped", "values_clipped")):
        block = summary[section]
        print(f"\n{title}: {block['total']}")
        for key, n in block.get("by_field", block.get("by_file", {})).items():
            print(f"  - {key}: {n}")

    for w in summary["warnings"]:
        print(f"\nWARNING: {w}")


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT_DIR
    clean_data, data_quality_summary = load_and_clean(folder)
    print_summary(data_quality_summary)
    print("\nClean arrays:")
    for key, arr in clean_data.items():
        print(f"  {key:20s} shape={arr.shape}  min={arr.min():8.2f}  max={arr.max():8.2f}")
