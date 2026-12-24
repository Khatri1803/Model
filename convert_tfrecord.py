"""Convert one fire from the "Next Day Wildfire Spread" TFRecord files into Fireline CSVs.

    python convert_tfrecord.py FILE.tfrecord --list          # show the best fires in the file
    python convert_tfrecord.py FILE.tfrecord                 # convert the best one
    python convert_tfrecord.py FILE.tfrecord --sample 219    # convert a specific one

Each sample in the dataset is one fire on a 64x64 grid, so one sample = one Fireline run.
Writes grid.csv and historical_ignitions.csv to a new folder, data_ndws/<file>_<sample>/,
and prints the run_mission.py command. Existing CSVs are never overwritten.
run_mission.py and the dashboard also open .tfrecord files directly, using this module.
Offline; needs only numpy and pandas (no TensorFlow).

How the dataset's layers are mapped:
    vegetation_density  NDVI / 10000, clipped to 0..1
    moisture            relative humidity / 100, from specific humidity, mean of the day's
                        min/max temperature, and air pressure at that elevation
    wind_speed          vs (already m/s)
    wind_direction      th (degrees clockwise from north, taken as where wind comes FROM)
    elevation           (elevation - lowest cell) / 10. Dataset cells are 1 km but Fireline
                        cells are 100 m, so dividing by 10 keeps the real slope angles.
    burned history      PrevFireMask (cells already on fire on the first day)

The next-day FireMask is the answer, so it is never written to the CSVs.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline import _csv_files

SIZE = 64
NEEDED = ("elevation", "NDVI", "vs", "th", "sph", "tmmn", "tmmx", "PrevFireMask", "FireMask")
EXTRA = ("erc", "pdsi", "pr", "population")     # kept as context columns when present
MAIN = ("elevation", "vegetation_density", "moisture", "wind_speed", "wind_direction")


# ---------------------------------------------------------------- TFRecord reading
def _varint(buf: bytes, i: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = buf[i]
        i += 1
        result |= (byte & 0x7F) << shift
        if byte < 0x80:
            return result, i
        shift += 7


def _fields(buf: bytes):
    """Yield (field_number, value) for each field of a protobuf message."""
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        wire = key & 7
        if wire == 0:
            value, i = _varint(buf, i)
        else:
            if wire == 2:
                n, i = _varint(buf, i)
            elif wire in (1, 5):
                n = 8 if wire == 1 else 4
            else:
                raise ValueError("not a valid TFRecord example")
            value = buf[i:i + n]
            i += n
        yield key >> 3, value


def _records(source):
    """Yield each raw record of a .tfrecord path or open binary file."""
    if isinstance(source, (str, Path)):
        with open(source, "rb") as f:
            yield from _records(f)
        return
    source.seek(0)
    while header := source.read(12):                    # uint64 length + crc
        if len(header) < 12:
            raise ValueError("file is cut short")
        n = struct.unpack("<Q", header[:8])[0]
        if n > 1 << 28:
            raise ValueError("not a TFRecord file")
        record = source.read(n)
        if len(record) < n or len(source.read(4)) < 4:
            raise ValueError("file is cut short")
        yield record


def _parse(record: bytes) -> dict:
    """One record as {layer name: 64x64 float array}; row 0 = north."""
    sample = {}
    try:
        for _, features in _fields(record):
            for _, entry in _fields(features):
                parts = dict(_fields(entry))
                for kind, values in _fields(parts[2]):
                    if kind != 2:                       # 2 = float list
                        continue
                    raw = b"".join(v for _, v in _fields(values))
                    arr = np.frombuffer(raw, "<f4").astype(float)
                    if arr.size == SIZE * SIZE:
                        sample[parts[1].decode()] = arr.reshape(SIZE, SIZE)
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError("not a valid TFRecord example") from exc
    missing = [k for k in NEEDED if k not in sample]
    if missing:
        raise ValueError(f"missing 64x64 layer(s): {', '.join(missing)}")
    return sample


def scan(source) -> list[tuple[int, int, int]]:
    """Clean fires as (sample, cells burning day 1, day 2), largest day-1 fire first."""
    rows = []
    for i, record in enumerate(_records(source)):
        s = _parse(record)
        prev = s["PrevFireMask"]
        fire = int((prev == 1).sum())
        if fire and (prev != -1).all() and blank_share(to_layers(s)) == 0:
            rows.append((i, fire, int((s["FireMask"] == 1).sum())))
    return sorted(rows, key=lambda r: (-r[1], r[0]))


def load_sample(source, index: int | None = None) -> tuple[int, dict]:
    """Return (index, sample); index None picks the largest clean fire."""
    if index is None:
        rows = scan(source)
        if not rows:
            raise ValueError("no clean fire found in this file; choose one with --sample N")
        index = rows[0][0]
    for i, record in enumerate(_records(source)):
        if i == index:
            return i, _parse(record)
    raise ValueError(f"there is no sample {index} in this file")


def find_tfrecords(path) -> list[Path]:
    """The .tfrecord file itself, or those in a folder that has no CSV files."""
    path = Path(path)
    if path.is_file():
        return [path] if path.suffix.lower() == ".tfrecord" else []
    if not path.is_dir() or _csv_files(path):
        return []
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".tfrecord")


# ---------------------------------------------------------------- conversion
def _valid(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Blank impossible values; the Fireline pipeline fills blanks from neighbours."""
    return np.where((arr >= lo) & (arr <= hi), arr, np.nan)


def to_layers(s: dict) -> dict:
    elev = _valid(s["elevation"], -500, 9000)
    temp_c = (_valid(s["tmmn"], 200, 340) + _valid(s["tmmx"], 200, 340)) / 2 - 273.15
    q = _valid(s["sph"], 1e-5, 0.05)
    pressure = 1013.25 * (1 - 2.25577e-5 * elev) ** 5.25588                 # hPa
    vapour = q * pressure / (0.622 + 0.378 * q)
    saturation = 6.112 * np.exp(17.67 * temp_c / (temp_c + 243.5))
    layers = {
        "elevation": (elev - np.nanmin(elev)) / 10 if np.isfinite(elev).any() else elev,
        "vegetation_density": np.clip(_valid(s["NDVI"], -10000, 10000) / 10000, 0, 1),
        "moisture": np.clip(vapour / saturation, 0, 1),
        "wind_speed": _valid(s["vs"], 0, 60),
        "wind_direction": _valid(s["th"], 0, 360),
        "elevation_real_m": elev,
        "temperature_c": temp_c,
    }
    layers.update({k: s[k] for k in EXTRA if k in s})
    return layers


def blank_share(layers: dict) -> float:
    return max(float(np.isnan(layers[k]).mean()) for k in MAIN)


def ignition_cell(prev_fire: np.ndarray) -> tuple[int, int]:
    """The burning cell closest to the middle of the first day's fire."""
    cells = np.argwhere(prev_fire == 1)
    nearest = ((cells - cells.mean(axis=0)) ** 2).sum(axis=1).argmin()
    return int(cells[nearest][0]), int(cells[nearest][1])


def write_csvs(sample: dict, out: Path) -> tuple[int, int] | None:
    """Write the Fireline CSVs to `out`; return the ignition (row, col), None if no day-1 fire."""
    out.mkdir(parents=True, exist_ok=True)
    y, x = np.indices((SIZE, SIZE))
    pd.DataFrame({"x": x.ravel(), "y": y.ravel(),
                  **{k: v.ravel().round(4) for k, v in to_layers(sample).items()}}
                 ).to_csv(out / "grid.csv", index=False)
    burning = np.argwhere(sample["PrevFireMask"] == 1)
    pd.DataFrame({"x": burning[:, 1], "y": burning[:, 0], "burned": 1}
                 ).to_csv(out / "historical_ignitions.csv", index=False)
    return ignition_cell(sample["PrevFireMask"]) if len(burning) else None


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert one Next Day Wildfire Spread fire to Fireline CSVs.")
    ap.add_argument("file", type=Path, help="a .tfrecord file")
    ap.add_argument("--sample", type=int, help="which fire to convert, counting from 0 (default: best one)")
    ap.add_argument("--list", action="store_true", help="show the 10 best fires and stop")
    ap.add_argument("--output", type=Path, help="output folder (default: data_ndws/<file>_<sample>)")
    args = ap.parse_args()

    if not args.file.is_file():
        print(f"File not found: {args.file}", file=sys.stderr)
        return 1

    try:
        if args.list:
            print("sample  burning cells day 1  burning cells day 2")
            for i, day1, day2 in scan(args.file)[:10]:
                print(f"{i:6d}  {day1:19d}  {day2:19d}")
            return 0
        index, sample = load_sample(args.file, args.sample)
    except ValueError as exc:
        print(f"Could not read {args.file}: {exc}", file=sys.stderr)
        return 1

    short = args.file.stem.replace("next_day_wildfire_spread_", "")
    out = args.output or Path(__file__).resolve().parent / "data_ndws" / f"{short}_{index:04d}"
    if any(out.glob("*.csv")):
        print(f"{out} already contains CSV files; choose another folder with --output.", file=sys.stderr)
        return 1
    ignition = write_csvs(sample, out)
    print(f"Sample {index}: {int((sample['PrevFireMask'] == 1).sum())} cells burning on day 1, "
          f"{blank_share(to_layers(sample)):.1%} of cells blank in the worst layer\nWrote {out}")
    if ignition:
        r, c = ignition
        print(f"Ignition: row {r}, col {c}\n\nNow run:\n  python run_mission.py "
              f'--input "{out}" --output "results_ndws/{out.name}" --ignition {r} {c}')
    else:
        print("This sample has no day-1 fire, so pick an ignition cell yourself.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
