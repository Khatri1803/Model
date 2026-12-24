"""Load and clean the Ooty Hacks 2026 organiser datasets (Mission 01 + The Blackout).

    from ooty_data import load_dataset, is_ooty_folder
    ds = load_dataset("F:/dataooty/dataset")
    ds.report            # data quality report (what was fixed, per file)

Grid convention (same as the rest of Fireline): arrays are [row, col], row 0 = NORTH
edge, col 0 = WEST edge. The organiser files use metres with y increasing northwards
(checked against the CAL01 fire, which drifts north while the wind blows from the
south), so  row = (H - 1) - y_m / 100  and  col = x_m / 100.
cell_id "Cnnnn" = (y_m / 100) * 64 + x_m / 100, checked for every terrain row.

Every fix is counted in ds.report; nothing is silently dropped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

CELL_M = 100.0
TICK_MIN = 10.0
FT_TO_M = 0.3048
MISSING = -999.0
MAX_WIND_MS = 40.0          # above this a station reading is a sensor fault

REQUIRED_FILES = ("terrain.csv", "resources.csv", "thermal_packets.csv",
                  "weather_packets.csv", "checkpoints.csv", "scenario_catalog.csv")


def is_ooty_folder(folder) -> bool:
    folder = Path(folder)
    return folder.is_dir() and all((folder / f).is_file() for f in REQUIRED_FILES)


@dataclass
class Unit:
    unit_id: str
    row: int
    col: int
    speed_cells: float       # cells of travel per 10-minute tick
    capacity: int            # cells one load can treat
    cooldown_ticks: int      # ticks to refill after a load is used up


@dataclass
class Dataset:
    folder: Path
    H: int
    W: int
    elevation: np.ndarray            # metres
    fuel: np.ndarray                 # 0..1
    moisture: np.ndarray             # 0..1 (fuel moisture)
    burnable: np.ndarray             # bool (rock does not burn)
    land_cover: np.ndarray           # str
    units: list[Unit]
    scenarios: pd.DataFrame          # scenario_id, split, initial_step, last_truth_step, ignition row/col
    checkpoints: pd.DataFrame
    thermal: pd.DataFrame            # cleaned: scenario_id, source_id, row, col, event_step, available_step, value, quality
    weather: pd.DataFrame            # cleaned station packets: scenario_id, station, event/available step, row/col (float), ws, wdir, temp, rh
    climatology: pd.DataFrame        # weather.csv cleaned: station, hour, row/col, ws, wdir, temp, rh
    transitions: pd.DataFrame | None
    truth: dict = field(default_factory=dict)   # (scenario, cutoff) -> {burning, affected, new3, new6, burnable}
    report: dict = field(default_factory=dict)

    # ---- coordinates ------------------------------------------------------
    def rc(self, cell_ids) -> tuple[np.ndarray, np.ndarray]:
        n = pd.Series(cell_ids).astype(str).str.lstrip("Cc").astype(int).to_numpy()
        return (self.H - 1) - n // self.W, n % self.W

    def cell_id(self, row: int, col: int) -> str:
        return f"C{((self.H - 1) - row) * self.W + col:04d}"

    def xy_to_rc(self, x_m, y_m) -> tuple[np.ndarray, np.ndarray]:
        """Fractional (row, col) of a point in metres (terrain x_m, y_m = col, row * 100)."""
        return ((self.H - 1) - np.asarray(y_m, float) / CELL_M,
                np.asarray(x_m, float) / CELL_M)


# --------------------------------------------------------------------------
def _num(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    return v.where(v != MISSING)


def _dedupe(df: pd.DataFrame, name: str, rep: dict, key=None) -> pd.DataFrame:
    n0 = len(df)
    df = df.drop_duplicates()
    exact = n0 - len(df)
    conflicts = 0
    if key is not None:
        conflicts = int(df.duplicated(key, keep=False).sum())
    rep.setdefault(name, {})["exact_duplicates_removed"] = int(exact)
    if key is not None:
        rep[name]["conflicting_duplicate_keys"] = conflicts
    return df


def _neighbour_fill(arr: np.ndarray, ok: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Fill ~ok cells with the mean of valid 8-neighbours, repeatedly; then fallback."""
    a = np.where(ok, arr, np.nan)
    for _ in range(4):
        if not np.isnan(a).any():
            break
        pad = np.pad(a, 1, constant_values=np.nan)
        stack = np.stack([pad[1 + dr:1 + dr + a.shape[0], 1 + dc:1 + dc + a.shape[1]]
                          for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc])
        with np.errstate(all="ignore"):
            mean = np.nanmean(stack, axis=0)
        a = np.where(np.isnan(a), mean, a)
    return np.where(np.isnan(a), fallback, a)


def _clean_wind(df: pd.DataFrame, rep: dict, name: str) -> pd.DataFrame:
    r = rep.setdefault(name, {})
    unit = df["speed_unit"].astype(str).str.strip().str.lower()
    ws = _num(df["wind_speed"])
    kmh = unit.isin(["km/h", "kmh", "kph"])
    r["speed_km_h_converted"] = int(kmh.sum())
    ws = np.where(kmh, ws / 3.6, ws)
    ws = pd.Series(ws, index=df.index)
    bad_ws = ws.notna() & ((ws < 0) | (ws > MAX_WIND_MS))
    r["wind_speed_missing"] = int(ws.isna().sum())
    r["wind_speed_invalid_removed"] = int(bad_ws.sum())
    ws = ws.where(~bad_ws)
    wd = _num(df["wind_from_deg"])
    bad_wd = wd.notna() & ((wd < 0) | (wd > 360))
    r["wind_direction_missing"] = int(wd.isna().sum())
    r["wind_direction_invalid_removed"] = int(bad_wd.sum())
    wd = wd.where(~bad_wd) % 360
    t = _num(df["temp_c"])
    bad_t = t.notna() & ((t < -30) | (t > 60))
    rh = _num(df["humidity_pct"])
    bad_rh = rh.notna() & ((rh < 0) | (rh > 100))
    r["temperature_invalid_removed"] = int(bad_t.sum())
    r["humidity_invalid_removed"] = int(bad_rh.sum())
    out = df.assign(ws=ws, wdir=wd, temp=t.where(~bad_t), rh=rh.where(~bad_rh))
    return out


def _spatial_spikes(df: pd.DataFrame, group: list[str], rep: dict, name: str) -> pd.DataFrame:
    """Wind speeds far from the other stations at the same moment are sensor spikes."""
    med = df.groupby(group)["ws"].transform("median")
    mad = df.groupby(group)["ws"].transform(lambda s: (s - s.median()).abs().median())
    spike = df["ws"].notna() & ((df["ws"] - med).abs() > 5 * (1.4826 * mad + 0.5))
    rep.setdefault(name, {})["wind_speed_spikes_removed"] = int(spike.sum())
    return df.assign(ws=df["ws"].where(~spike))


# --------------------------------------------------------------------------
def load_dataset(folder) -> Dataset:
    folder = Path(folder)
    missing = [f for f in REQUIRED_FILES if not (folder / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{folder} is missing {', '.join(missing)}")
    rep: dict = {}

    # ---- terrain ------------------------------------------------------------
    t = pd.read_csv(folder / "terrain.csv")
    t["cell_id"] = t["cell_id"].astype(str).str.strip()
    t = _dedupe(t, "terrain.csv", rep, key="cell_id")
    t = t.drop_duplicates("cell_id", keep="first")
    W = int(round(t["x_m"].max() / CELL_M)) + 1
    H = int(round(t["y_m"].max() / CELL_M)) + 1
    num = t["cell_id"].str.lstrip("Cc").astype(int)
    xi, yi = (t["x_m"] / CELL_M).round().astype(int), (t["y_m"] / CELL_M).round().astype(int)
    rep["terrain.csv"]["cell_id_mismatches"] = int((num != yi * W + xi).sum())
    rows, cols = (H - 1) - yi.to_numpy(), xi.to_numpy()
    rep["terrain.csv"]["cells_present"] = int(len(t))
    rep["terrain.csv"]["cells_missing"] = int(H * W - len(t))

    elev = _num(t["elevation"])
    ft = t["elevation_unit"].astype(str).str.strip().str.lower().isin(["ft", "feet", "foot"])
    rep["terrain.csv"]["elevation_feet_converted"] = int(ft.sum())
    elev = np.where(ft, elev * FT_TO_M, elev)
    fuel = _num(t["fuel_density"])
    bad_fuel = fuel.isna() | (fuel < 0) | (fuel > 1)
    rep["terrain.csv"]["fuel_density_missing_or_invalid_filled"] = int(bad_fuel.sum())
    moist = _num(t["fuel_moisture"])
    bad_m = moist.isna() | (moist < 0) | (moist > 1)
    rep["terrain.csv"]["fuel_moisture_missing_or_invalid_filled"] = int(bad_m.sum())

    def grid(values, fill=np.nan, dtype=float):
        g = np.full((H, W), fill, dtype=dtype)
        g[rows, cols] = values
        return g

    E = grid(elev)
    F = grid(fuel.where(~bad_fuel))
    M = grid(moist.where(~bad_m))
    LC = grid(t["land_cover"].astype(str).str.strip().str.lower().to_numpy(), "unknown", object)
    # Fill gaps from neighbours; fuel falls back to its land-cover median.
    lc_med = pd.Series(F.ravel()).groupby(LC.ravel()).median()
    F = _neighbour_fill(F, ~np.isnan(F), np.vectorize(lambda k: lc_med.get(k, np.nanmedian(F)))(LC))
    M = _neighbour_fill(M, ~np.isnan(M), np.full((H, W), np.nanmedian(M)))
    E = _neighbour_fill(E, ~np.isnan(E), np.full((H, W), np.nanmedian(E)))
    burnable = LC != "rock"
    rep["terrain.csv"]["non_burnable_rock_cells"] = int((~burnable).sum())

    # ---- resources ------------------------------------------------------------
    r = _dedupe(pd.read_csv(folder / "resources.csv"), "resources.csv", rep, key="unit_id")
    units = []
    for _, u in r.drop_duplicates("unit_id").iterrows():
        n = int(str(u["start_cell"]).strip().lstrip("Cc"))
        units.append(Unit(str(u["unit_id"]), (H - 1) - n // W, n % W,
                          speed_cells=float(u["speed_m_per_min"]) * TICK_MIN / CELL_M,
                          capacity=int(u["capacity_cells"]),
                          cooldown_ticks=int(math.ceil(float(u["cooldown_min"]) / TICK_MIN))))

    # ---- scenarios / checkpoints ---------------------------------------------
    sc = pd.read_csv(folder / "scenario_catalog.csv")
    n = sc["initial_ignition_cell"].astype(str).str.lstrip("Cc").astype(int)
    sc = sc.assign(ign_row=(H - 1) - n // W, ign_col=n % W)
    cp = pd.read_csv(folder / "checkpoints.csv").drop_duplicates()

    # ---- thermal packets ------------------------------------------------------
    th = pd.read_csv(folder / "thermal_packets.csv")
    th = _dedupe(th, "thermal_packets.csv", rep, key="packet_id")
    th = th.drop_duplicates("packet_id")
    rt = rep["thermal_packets.csv"]
    v = _num(th["thermal_value"])
    unit = th["thermal_unit"].astype(str).str.strip().str.lower()
    pct = unit.isin(["pct", "percent", "%"])
    rt["percent_values_converted"] = int((pct & v.notna()).sum())
    rt["missing_or_-999_dropped"] = int(v.isna().sum())
    bad = v.notna() & ((v < 0) | (pct & (v > 100)) | (~pct & (v > 1)))
    rt["out_of_range_artifacts_dropped"] = int(bad.sum())
    late = th["available_step"] < th["event_step"]
    rt["arrives_before_measured_dropped"] = int(late.sum())
    value = np.where(pct, v / 100.0, v)
    keep = v.notna() & ~bad & ~late
    trow, tcol = (H - 1) - th["cell_id"].str.lstrip("Cc").astype(int) // W, \
        th["cell_id"].str.lstrip("Cc").astype(int) % W
    thermal = pd.DataFrame({
        "scenario_id": th["scenario_id"], "source_id": th["source_id"].astype(str),
        "row": trow, "col": tcol, "event_step": th["event_step"].astype(int),
        "available_step": th["available_step"].astype(int), "value": value,
        "quality": _num(th["quality_hint"]).clip(0, 1).fillna(0.5)})[keep.to_numpy()]
    rt["packets_used"] = int(len(thermal))

    # ---- weather packets (per scenario) and climatology -----------------------
    wp = pd.read_csv(folder / "weather_packets.csv")
    wp = _dedupe(wp, "weather_packets.csv", rep, key="packet_id").drop_duplicates("packet_id")
    wp = _clean_wind(wp, rep, "weather_packets.csv")
    wp = _spatial_spikes(wp, ["scenario_id", "event_step"], rep, "weather_packets.csv")
    wr, wc = (H - 1) - wp["y_m"] / CELL_M, wp["x_m"] / CELL_M
    weather = pd.DataFrame({"scenario_id": wp["scenario_id"], "station": wp["station_id"],
                            "event_step": wp["event_step"].astype(int),
                            "available_step": wp["available_step"].astype(int),
                            "row": wr, "col": wc, "ws": wp["ws"], "wdir": wp["wdir"],
                            "temp": wp["temp"], "rh": wp["rh"]})
    clim = pd.DataFrame()
    if (folder / "weather.csv").is_file():
        wb = pd.read_csv(folder / "weather.csv")
        wb = _dedupe(wb, "weather.csv", rep, key=["station_id", "hour"])
        wb = _clean_wind(wb, rep, "weather.csv")
        wb = _spatial_spikes(wb, ["hour"], rep, "weather.csv")
        clim = pd.DataFrame({"station": wb["station_id"], "hour": wb["hour"],
                             "row": (H - 1) - wb["y_m"] / CELL_M, "col": wb["x_m"] / CELL_M,
                             "ws": wb["ws"], "wdir": wb["wdir"], "temp": wb["temp"], "rh": wb["rh"]})

    # ---- historical transitions (supplementary training data) -----------------
    tr = None
    if (folder / "historical_transitions.csv").is_file():
        tr = pd.read_csv(folder / "historical_transitions.csv")
        tr = _dedupe(tr, "historical_transitions.csv", rep)
        cols_needed = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms",
                       "distance_m", "ignited_next_step"]
        for c in cols_needed:
            tr[c] = _num(tr[c])
        miss = tr[cols_needed].isna().any(axis=1)
        rep["historical_transitions.csv"]["rows_with_missing_values_dropped"] = int(miss.sum())
        tr = tr[~miss].reset_index(drop=True)
        rep["historical_transitions.csv"]["rows_used"] = int(len(tr))

    # ---- calibration truth ------------------------------------------------------
    truth = {}
    if (folder / "calibration_truth.csv").is_file():
        ct = pd.read_csv(folder / "calibration_truth.csv").drop_duplicates()
        n = ct["cell_id"].astype(str).str.lstrip("Cc").astype(int)
        ct = ct.assign(row=(H - 1) - n // W, col=n % W)
        for (s, k), g in ct.groupby(["scenario_id", "cutoff_step"]):
            d = {}
            for name, colname in (("burning", "burning_now"), ("affected", "affected_now"),
                                  ("new3", "new_affected_3"), ("new6", "new_affected_6"),
                                  ("burnable", "burnable")):
                a = np.zeros((H, W), np.int8)
                a[g["row"], g["col"]] = g[colname]
                d[name] = a
            truth[(s, int(k))] = d
        rep["calibration_truth.csv"] = {"scenario_checkpoints": len(truth),
                                        "burnable_matches_land_cover": bool(all(
                                            (d["burnable"].astype(bool) == burnable).all()
                                            for d in truth.values()))}

    return Dataset(folder, H, W, E, np.clip(F, 0, 1), np.clip(M, 0, 1), burnable, LC, units,
                   sc, cp, thermal.reset_index(drop=True), weather.reset_index(drop=True),
                   clim, tr, truth, rep)


if __name__ == "__main__":
    import json
    import sys
    ds = load_dataset(sys.argv[1] if len(sys.argv) > 1 else "data_ooty")
    print(json.dumps(ds.report, indent=2))
    print("grid", ds.H, ds.W, "units", [(u.unit_id, u.row, u.col, u.speed_cells, u.capacity,
                                          u.cooldown_ticks) for u in ds.units])
