"""Generate fake 64x64 grid data for a wildfire simulation.

Creates data/ with:
  - grid.csv                  one row per cell: elevation, vegetation_density,
                              moisture, wind_speed, wind_direction
  - historical_ignitions.csv  x, y, burned

Intentional dirt for testing data-cleaning code:
  - a few NaN values in grid.csv and historical_ignitions.csv
  - a few duplicate rows in both files
"""

from pathlib import Path

import numpy as np
import pandas as pd

SIZE = 64
SEED = 42
N_IGNITIONS = 200
N_NANS = 15          # per column that gets NaNs
N_DUPLICATES = 10    # duplicate rows per file

rng = np.random.default_rng(SEED)
OUT_DIR = Path(__file__).parent / "data"


def smooth(field, passes=3):
    """Cheap blur (neighbor averaging) so random fields look spatially coherent."""
    for _ in range(passes):
        padded = np.pad(field, 1, mode="edge")
        field = (
            padded[1:-1, 1:-1] + padded[:-2, 1:-1] + padded[2:, 1:-1]
            + padded[1:-1, :-2] + padded[1:-1, 2:]
        ) / 5.0
    return field


def make_grid():
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    cx = cy = (SIZE - 1) / 2

    # Elevation: Gaussian hill in the center + small noise, clipped to 0-500 m
    dist2 = (x - cx) ** 2 + (y - cy) ** 2
    hill = 450 * np.exp(-dist2 / (2 * (SIZE / 5) ** 2))
    elevation = np.clip(hill + smooth(rng.normal(0, 30, (SIZE, SIZE))) + 25, 0, 500)

    # Vegetation density: noisy, thinner at high elevation
    veg = smooth(rng.random((SIZE, SIZE)), passes=4)
    veg = (veg - veg.min()) / (veg.max() - veg.min())
    vegetation = np.clip(veg * (1 - 0.5 * elevation / 500) + 0.2, 0, 1)

    # Moisture: smooth random field, a bit wetter in low areas
    moist = smooth(rng.random((SIZE, SIZE)), passes=5)
    moist = (moist - moist.min()) / (moist.max() - moist.min())
    moisture = np.clip(moist * (1 - 0.3 * elevation / 500) + 0.1, 0, 1)

    # Wind: speed in m/s, direction in degrees (0-360)
    wind_speed = np.clip(smooth(rng.normal(8, 3, (SIZE, SIZE))), 0, None)
    wind_direction = (225 + smooth(rng.normal(0, 25, (SIZE, SIZE)))) % 360

    return pd.DataFrame({
        "x": x.ravel(),
        "y": y.ravel(),
        "elevation": elevation.ravel().round(2),
        "vegetation_density": vegetation.ravel().round(3),
        "moisture": moisture.ravel().round(3),
        "wind_speed": wind_speed.ravel().round(2),
        "wind_direction": wind_direction.ravel().round(1),
    })


def make_ignitions(grid):
    xs = rng.integers(0, SIZE, N_IGNITIONS)
    ys = rng.integers(0, SIZE, N_IGNITIONS)

    # Burn probability rises with dry, vegetated cells
    cells = grid.set_index(["x", "y"])
    prob = np.array([
        cells.loc[(a, b), "vegetation_density"] * (1 - cells.loc[(a, b), "moisture"])
        for a, b in zip(xs, ys)
    ])
    burned = (rng.random(N_IGNITIONS) < prob).astype(int)
    return pd.DataFrame({"x": xs, "y": ys, "burned": burned})


def add_nans(df, columns, n):
    df = df.copy()
    for col in columns:
        idx = rng.choice(df.index, size=n, replace=False)
        df[col] = df[col].astype(float)
        df.loc[idx, col] = np.nan
    return df


def add_duplicates(df, n):
    dupes = df.sample(n=n, random_state=SEED)
    return pd.concat([df, dupes], ignore_index=True).sample(
        frac=1, random_state=SEED
    ).reset_index(drop=True)


def main():
    OUT_DIR.mkdir(exist_ok=True)

    grid = make_grid()
    ignitions = make_ignitions(grid)

    # Make the data messy on purpose
    grid = add_nans(grid, ["elevation", "vegetation_density", "moisture",
                           "wind_speed", "wind_direction"], N_NANS)
    grid = add_duplicates(grid, N_DUPLICATES)

    ignitions = add_nans(ignitions, ["burned"], 5)
    ignitions = add_duplicates(ignitions, 8)

    grid.to_csv(OUT_DIR / "grid.csv", index=False)
    ignitions.to_csv(OUT_DIR / "historical_ignitions.csv", index=False)

    print(f"Saved to {OUT_DIR}/")
    print(f"  grid.csv                 {len(grid)} rows "
          f"({SIZE*SIZE} cells + {N_DUPLICATES} duplicates), "
          f"{int(grid.isna().sum().sum())} NaNs")
    print(f"  historical_ignitions.csv {len(ignitions)} rows, "
          f"{int(ignitions.isna().sum().sum())} NaNs, "
          f"{int(ignitions.duplicated().sum())} duplicates")


if __name__ == "__main__":
    main()
