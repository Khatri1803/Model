"""Convert the UCI / Kaggle Forest Fires dataset to the 64x64 Fireline format (offline).

    python convert_dataset.py

Reads   raw_forestfires.csv            (X, Y, FFMC, DMC, DC, ISI, temp, RH, wind, rain, area)
Writes  data/historical_ignitions.csv  x, y, burned (one row per cell)
        data/grid.csv                  moisture and wind_speed replaced, all else preserved
        data/adaption_input.csv        prompt, completion (upload to Adaption.ai)

The first run copies the original grid.csv and historical_ignitions.csv to data_backup/.

Notes on the data
  * The raw park map is only 9x9, so positions inside each raw square are jittered
    (seed 42). They are approximate placements, not surveyed coordinates.
  * Rows with area = 0 are recorded fires smaller than 0.01 ha. Here they mean "not burned".
  * Raw wind is km/h. The simulator uses m/s, so grid.csv gets wind / 3.6.
  * RH / 100 is used as a stand-in for fuel moisture. 517 observations cannot fill 4096
    cells directly, so each cell gets a distance-weighted average of the observations.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
GRID_SIZE = 64
SEED = 42
JITTER_CELLS = 3.0        # raw squares are about 8 to 9 cells apart, so squares stay separate
SMOOTHING_CELLS = 5.0     # width of the distance weighting used to fill the grid
KMH_PER_MS = 3.6
X_RANGE, Y_RANGE = (1, 9), (2, 9)
NEEDED = ("X", "Y", "FFMC", "DMC", "temp", "RH", "wind", "rain", "area")


def read_raw(path: Path) -> pd.DataFrame:
    """Load the raw file; column names are matched ignoring case and spaces."""
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    lookup = {str(c).strip().lower(): c for c in df.columns}
    missing = [c for c in NEEDED if c.lower() not in lookup]
    if missing:
        raise ValueError(f"{path.name} is missing column(s): {', '.join(missing)}")
    df = df[[lookup[c.lower()] for c in NEEDED]].set_axis(list(NEEDED), axis=1)
    df = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    clean = df.dropna().reset_index(drop=True)
    if len(clean) < len(df):
        print(f"  note: skipped {len(df) - len(clean)} raw row(s) with missing values")
    if clean.empty:
        raise ValueError(f"{path.name} has no usable rows")
    return clean


def to_grid(values: pd.Series, lo: float, hi: float, rng: np.random.Generator) -> np.ndarray:
    """Scale lo..hi onto 0..63, add jitter, and keep the result on the grid."""
    scaled = (values.to_numpy(float) - lo) / (hi - lo) * (GRID_SIZE - 1)
    jitter = rng.uniform(-JITTER_CELLS, JITTER_CELLS, len(scaled))
    return np.clip(np.rint(scaled + jitter), 0, GRID_SIZE - 1).astype(int)


def one_row_per_cell(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (x, y); a cell counts as burned if any of its records burned."""
    return df.groupby(["x", "y"], as_index=False)["burned"].max()


def interpolate(x, y, values, cell_x, cell_y) -> np.ndarray:
    """Gaussian distance-weighted average of the observations at each grid cell."""
    d2 = (cell_x[:, None] - x[None, :]) ** 2 + (cell_y[:, None] - y[None, :]) ** 2
    d2 = d2 - d2.min(axis=1, keepdims=True)      # keeps weights non-zero far from any record
    w = np.exp(-d2 / (2 * SMOOTHING_CELLS ** 2))
    return (w @ values) / w.sum(axis=1)


def update_grid(path: Path, raw: pd.DataFrame, x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """grid.csv with new moisture and wind_speed. Read as text, so other columns stay exact."""
    grid = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in ("x", "y") if c not in grid.columns]
    if missing:
        raise ValueError(f"{path} is missing column(s): {', '.join(missing)}")
    gx = pd.to_numeric(grid["x"], errors="coerce").to_numpy(float)
    gy = pd.to_numeric(grid["y"], errors="coerce").to_numpy(float)
    ok = np.isfinite(gx) & np.isfinite(gy)
    moisture = np.clip(raw["RH"].to_numpy(float) / 100.0, 0.0, 1.0)
    wind_ms = np.maximum(raw["wind"].to_numpy(float), 0.0) / KMH_PER_MS
    for col, values, nd in (("moisture", moisture, 3), ("wind_speed", wind_ms, 2)):
        new = interpolate(x, y, values, gx[ok], gy[ok])
        if col not in grid.columns:
            grid[col] = ""
        grid.loc[ok, col] = [f"{v:.{nd}f}" for v in new]
    return grid


def adaption_rows(raw: pd.DataFrame, x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    prompts = [
        f"Wildfire risk assessment at grid cell ({cx}, {cy}): temperature={r.temp:g}C, "
        f"relative_humidity={r.RH:g}%, wind_speed={r.wind:g} km/h, rain={r.rain:g} mm, "
        f"FFMC={r.FFMC:g}, DMC={r.DMC:g}. Did a fire burn this cell?"
        for cx, cy, r in zip(x, y, raw.itertuples(index=False))]
    return pd.DataFrame({"prompt": prompts,
                         "completion": np.where(raw["area"] > 0, "burned", "not_burned")})


def save_csv(df: pd.DataFrame, path: Path) -> None:
    """Write to a temporary file first, so an interrupted run cannot leave half a file."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)


def back_up(data_dir: Path) -> Path:
    """Keep the pre-conversion files (outside data/, where the pipeline would load them)."""
    folder = data_dir.parent / f"{data_dir.name}_backup"
    folder.mkdir(exist_ok=True)
    for name in ("grid.csv", "historical_ignitions.csv"):
        if (data_dir / name).exists() and not (folder / name).exists():
            shutil.copy2(data_dir / name, folder / name)
    return folder


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Convert UCI Forest Fires data to the Fireline format")
    p.add_argument("--raw", type=Path, default=ROOT / "raw_forestfires.csv")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = p.parse_args(argv)

    if not args.raw.is_file():
        print("Forest Fires dataset not found. Nothing was changed.")
        print(f"  Save it as: {args.raw}")
        print("  Needed columns: X, Y, FFMC, DMC, DC, ISI, temp, RH, wind, rain, area")
        print("  Then run:   python convert_dataset.py")
        return 1
    grid_path = args.data_dir / "grid.csv"
    if not grid_path.is_file():
        print(f"Grid file not found: {grid_path}. Nothing was changed.")
        return 1

    # Compute everything before writing anything.
    try:
        raw = read_raw(args.raw)
        rng = np.random.default_rng(SEED)
        x = to_grid(raw["X"], *X_RANGE, rng)
        y = to_grid(raw["Y"], *Y_RANGE, rng)
        burned = (raw["area"] > 0).astype(int)
        events = one_row_per_cell(pd.DataFrame({"x": x, "y": y, "burned": burned}))
        grid = update_grid(grid_path, raw, x, y)
        adaption = adaption_rows(raw, x, y)
    except (ValueError, OSError) as exc:
        print(f"Conversion failed: {exc}. Nothing was changed.")
        return 1

    backup = back_up(args.data_dir)
    save_csv(events, args.data_dir / "historical_ignitions.csv")
    save_csv(grid, grid_path)
    save_csv(adaption, args.data_dir / "adaption_input.csv")

    moisture, wind = (pd.to_numeric(grid[c], errors="coerce") for c in ("moisture", "wind_speed"))
    print("CONVERSION SUMMARY")
    print(f"  raw rows used             {len(raw)} ({int(burned.sum())} burned, "
          f"{int((burned == 0).sum())} not burned)")
    print(f"  historical_ignitions.csv  {len(events)} cells, {int(events['burned'].sum())} burned "
          f"({len(raw) - len(events)} repeated-cell rows merged)")
    print(f"  grid.csv                  {len(grid)} rows; moisture {moisture.min():.2f}-{moisture.max():.2f} "
          f"(mean {moisture.mean():.2f}), wind {wind.min():.1f}-{wind.max():.1f} m/s (mean {wind.mean():.1f})")
    print(f"  adaption_input.csv        {len(adaption)} prompt/completion rows")
    print(f"  originals kept in         {backup}")
    print("Next: expand data/adaption_input.csv on Adaption.ai, save the download as "
          "data/adaption_expanded.csv, then run: python parse_adaption.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
