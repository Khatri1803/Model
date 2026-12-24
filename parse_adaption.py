"""Merge the Adaption.ai expanded dataset into data/historical_ignitions.csv (offline).

    python parse_adaption.py

Reads   data/adaption_expanded.csv   (prompt, completion; downloaded from Adaption.ai)
Updates data/historical_ignitions.csv (x, y, burned; one row per cell)

Expanded rows are synthetic. Where a cell already has a historical record, that record
is kept; expanded rows only add cells that had none. Re-running is therefore safe.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
GRID_SIZE = 64

_NUM = r"(-?\d+(?:\.\d+)?)"
COORDS = (re.compile(rf"\(\s*{_NUM}\s*,\s*{_NUM}\s*\)"),                        # (12, 30)
          re.compile(rf"\(?\bx\s*[=:]\s*{_NUM}\s*,?\s*(?:and\s+)?y\s*[=:]\s*{_NUM}", re.I))  # x=12, y=30
# "not_burned", "not burned", "unburned", "did not burn"
NEGATIVE = re.compile(r"\bnot[\s_-]*(?:be\s+|been\s+)?burn|\bun-?burn|n['’]t\s+burn", re.I)


def extract_xy(prompt: str):
    """(x, y) from the prompt, clipped to the grid, or None if there are no coordinates."""
    for pattern in COORDS:
        m = pattern.search(prompt)
        if m:
            return tuple(min(max(int(round(float(v))), 0), GRID_SIZE - 1) for v in m.groups())
    return None


def to_burned(completion: str) -> int:
    """1 if the text says "burned" and not "not_burned", else 0."""
    return int("burned" in completion.lower() and not NEGATIVE.search(completion))


def find_column(df: pd.DataFrame, name: str):
    """Exact column name first, otherwise a single column containing it."""
    lookup = {str(c).strip().lower(): c for c in df.columns}
    if name in lookup:
        return lookup[name]
    close = [c for key, c in lookup.items() if name in key]
    if len(close) == 1:
        return close[0]
    raise ValueError(f"expected a '{name}' column, found: {', '.join(map(str, df.columns))}")


def one_row_per_cell(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (x, y); a cell counts as burned if any of its records burned."""
    return df.groupby(["x", "y"], as_index=False)["burned"].max()


def read_expanded(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    prompts, completions = df[find_column(df, "prompt")], df[find_column(df, "completion")]
    rows, skipped = [], 0
    for prompt, completion in zip(prompts, completions):
        xy = extract_xy(prompt)
        if xy is None or not completion.strip():
            skipped += 1
            continue
        rows.append((*xy, to_burned(completion)))
    print(f"Expanded file: {len(df)} rows, {len(rows)} usable, "
          f"{skipped} skipped (no coordinates or empty completion)")
    if not rows:
        raise ValueError(f"no usable rows in {path.name}")
    return pd.DataFrame(rows, columns=["x", "y", "burned"])


def read_history(path: Path) -> pd.DataFrame:
    """Existing records, cleaned the way data_pipeline does (unknown outcome = not burned)."""
    if not path.is_file():
        return pd.DataFrame({"x": [], "y": [], "burned": []}, dtype=int)
    df = pd.read_csv(path, encoding="utf-8-sig")[["x", "y", "burned"]].apply(
        pd.to_numeric, errors="coerce")
    df["burned"] = df["burned"].fillna(0).clip(0, 1).round()
    df = df.dropna().round()
    on_grid = df["x"].between(0, GRID_SIZE - 1) & df["y"].between(0, GRID_SIZE - 1)
    return df[on_grid].astype(int)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Merge Adaption.ai output into historical_ignitions.csv")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = p.parse_args(argv)
    expanded_path = args.data_dir / "adaption_expanded.csv"
    history_path = args.data_dir / "historical_ignitions.csv"

    if not expanded_path.is_file():
        print("Expanded dataset not found. Nothing was changed.")
        print(f"  Upload {args.data_dir / 'adaption_input.csv'} to Adaption.ai (Expand Your Dataset),")
        print(f"  save the result as: {expanded_path}")
        print("  Then run: python parse_adaption.py")
        return 1
    try:
        raw_expanded = read_expanded(expanded_path)
        before = read_history(history_path)
    except (ValueError, KeyError, OSError) as exc:
        print(f"Merge failed: {exc}. Nothing was changed.")
        return 1

    history, expanded = one_row_per_cell(before), one_row_per_cell(raw_expanded)
    both = expanded.merge(history, on=["x", "y"], suffixes=("_new", "_old"))
    conflicts = int((both["burned_new"] != both["burned_old"]).sum())
    merged = (pd.concat([history, expanded]).drop_duplicates(["x", "y"], keep="first")
              .sort_values(["x", "y"]).astype(int))

    tmp = history_path.with_name(history_path.name + ".tmp")
    merged.to_csv(tmp, index=False)
    os.replace(tmp, history_path)

    print(f"Before merge : {len(before)} rows, {int(before['burned'].sum())} burned")
    print(f"After merge  : {len(merged)} rows, {int(merged['burned'].sum())} burned")
    print(f"  {len(merged) - len(history)} new cells added; {len(both)} expanded cells already had a "
          f"record ({conflicts} disagreed, existing record kept)")
    print(f"Saved {history_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
