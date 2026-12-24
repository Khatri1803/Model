"""Cellular-automata wildfire simulator on a grid (default 64x64, 100 m cells,
10 minutes per tick).

Cell states
    0 UNBURNED   fuel that has not caught fire
    1 BURNING    currently on fire (spreads to neighbours each tick)
    2 BURNED     fuel used up
    3 CONTAINED  suppressed by a crew, or naturally too wet to burn

Spread model (physics-inspired, empirical; not a Rothermel solver)
    Each tick, every BURNING cell tries to ignite each of its 8 UNBURNED
    neighbours with probability
        p = p_base * fuel * moisture_factor * wind_factor * slope_factor
    (clipped to [0, 1]) where
        fuel             = vegetation_density of the target cell
        moisture_factor  = 1 - moisture / moisture_extinction (target cell)
        wind_factor      = exp(c1*V) * exp(c2*V*(cos(theta) - 1))
                           V = wind speed (m/s) at the burning cell, theta =
                           angle between the spread direction and the
                           direction the wind blows towards
        slope_factor     = exp(slope_coeff * slope_angle_degrees), positive
                           angle = uphill from the burning cell to the target
    The wind/slope forms follow the common cellular-automata fire model of
    Alexandridis et al. (2008); the coefficients are NOT calibrated to a real
    fire, so tune SimParams before drawing real-world conclusions.

    A cell burns for 2-5 ticks (more fuel = longer) and tries to spread on
    every one of them, then becomes BURNED.

    Max spread speed is one cell per tick (600 m/h along a row or column).

Grid arrays are indexed [row, col]; row 0 is the NORTH edge, col 0 the WEST edge.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

UNBURNED, BURNING, BURNED, CONTAINED = 0, 1, 2, 3

REQUIRED_FIELDS = ("elevation", "vegetation_density", "moisture",
                   "wind_speed", "wind_direction")

# 8 neighbours as (d_row, d_col)
NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1),
             (0, -1),           (0, 1),
             (1, -1),  (1, 0),  (1, 1)]


@dataclass
class SimParams:
    cell_size_m: float = 100.0
    tick_minutes: float = 10.0
    p_base: float = 1.0               # spread probability at full fuel, zero moisture, no wind/slope
    moisture_extinction: float = 0.8  # moisture at/above which a cell will not burn (starts WET)
    slope_coeff: float = 0.078        # per degree of slope
    wind_c1: float = 0.045            # per m/s: overall wind boost
    wind_c2: float = 0.131            # per m/s: directional stretching
    burn_ticks_min: int = 2           # burn duration for the sparsest fuel
    burn_ticks_max: int = 5           # burn duration for the densest fuel
    wind_direction_is_from: bool = True  # True: degrees = where wind comes FROM (meteorological)


def _shift(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Return out where out[r+dr, c+dc] = a[r, c]; vacated cells are 0."""
    h, w = a.shape
    out = np.zeros_like(a)
    out[max(0, dr):min(h, h + dr), max(0, dc):min(w, w + dc)] = \
        a[max(0, -dr):min(h, h - dr), max(0, -dc):min(w, w - dc)]
    return out


class WildfireSimulator:
    def __init__(self, data: dict, seed: int | None = None,
                 params: SimParams | None = None):
        """data: dict of 2-D arrays (e.g. from data_pipeline.load_and_clean)."""
        self.params = params or SimParams()
        self.seed = seed

        arrays = {}
        for key in REQUIRED_FIELDS:
            if key not in data:
                raise KeyError(f"data is missing required array '{key}'")
            arrays[key] = np.asarray(data[key], dtype=float)
        shapes = {a.shape for a in arrays.values()}
        if len(shapes) != 1 or arrays["elevation"].ndim != 2:
            raise ValueError(f"all inputs must be 2-D arrays of one shape, got {shapes}")
        if any(np.isnan(a).any() for a in arrays.values()):
            raise ValueError("inputs contain NaN; clean them with data_pipeline first")

        self.shape = arrays["elevation"].shape
        self._moisture = arrays["moisture"]
        self._spread_p = self._build_spread_probabilities(arrays)
        veg = np.clip(arrays["vegetation_density"], 0.0, 1.0)
        p = self.params
        self._burn_duration = np.rint(
            p.burn_ticks_min + (p.burn_ticks_max - p.burn_ticks_min) * veg).astype(int)
        self.reset()

    # ------------------------------------------------------------------
    def _build_spread_probabilities(self, a: dict) -> list[np.ndarray]:
        """Precompute, for each of the 8 directions, p[r, c] = probability that a
        burning cell (r, c) ignites its neighbour in that direction in one tick.
        Terrain and weather are static, so this is done once."""
        p = self.params
        fuel = np.clip(a["vegetation_density"], 0.0, 1.0)
        moisture_factor = np.clip(1.0 - a["moisture"] / p.moisture_extinction, 0.0, 1.0)
        susceptibility = p.p_base * fuel * moisture_factor   # property of the TARGET cell

        wind_speed = np.maximum(a["wind_speed"], 0.0)
        wind_to = a["wind_direction"] % 360.0
        if p.wind_direction_is_from:
            wind_to = (wind_to + 180.0) % 360.0

        probs = []
        for dr, dc in NEIGHBORS:
            # Bring target-cell quantities onto the source cell's index.
            # Out-of-grid targets become 0 -> probability 0.
            target_susc = _shift(susceptibility, -dr, -dc)
            target_elev = _shift(a["elevation"], -dr, -dc)

            # Slope from source to target (positive = uphill)
            dist = p.cell_size_m * np.hypot(dr, dc)
            angle_deg = np.degrees(np.arctan((target_elev - a["elevation"]) / dist))
            slope_factor = np.exp(p.slope_coeff * angle_deg)

            # Wind: compass bearing of this spread direction (north = up = -row)
            bearing = np.degrees(np.arctan2(dc, -dr)) % 360.0
            cos_theta = np.cos(np.radians(bearing - wind_to))
            wind_factor = (np.exp(p.wind_c1 * wind_speed)
                           * np.exp(p.wind_c2 * wind_speed * (cos_theta - 1.0)))

            probs.append(np.clip(target_susc * wind_factor * slope_factor, 0.0, 1.0))
        return probs

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Clear all fire/suppression, restart tick count and the random stream."""
        self.rng = np.random.default_rng(self.seed)
        self.state = np.full(self.shape, UNBURNED, dtype=np.int8)
        self.state[self._moisture >= self.params.moisture_extinction] = CONTAINED  # too wet
        self.tick = 0
        self._burn_timer = np.zeros(self.shape, dtype=int)
        self._ever_ignited = np.zeros(self.shape, dtype=bool)
        self._containment_tick: int | None = None

    def _check_bounds(self, r: int, c: int) -> None:
        if not (0 <= r < self.shape[0] and 0 <= c < self.shape[1]):
            raise IndexError(f"cell ({r}, {c}) is outside the {self.shape} grid")

    def ignite(self, r: int, c: int) -> bool:
        """Start a fire at (row, col). False if the cell isn't UNBURNED (e.g. too wet)."""
        self._check_bounds(r, c)
        if self.state[r, c] != UNBURNED:
            return False
        self.state[r, c] = BURNING
        self._burn_timer[r, c] = 0
        self._ever_ignited[r, c] = True
        self._containment_tick = None
        return True

    def apply_suppression(self, r: int, c: int) -> bool:
        """Mark (row, col) CONTAINED. An UNBURNED cell becomes a firebreak; a BURNING
        cell is put out. BURNED/already-CONTAINED cells are unchanged (returns False)."""
        self._check_bounds(r, c)
        if self.state[r, c] not in (UNBURNED, BURNING):
            return False
        self.state[r, c] = CONTAINED
        self._check_extinguished()
        return True

    def step(self) -> None:
        """Advance one tick (tick_minutes of simulated time)."""
        burning = self.state == BURNING

        # Chance each cell survives all burning neighbours without igniting
        no_ignition = np.ones(self.shape)
        for k, (dr, dc) in enumerate(NEIGHBORS):
            no_ignition *= 1.0 - _shift(self._spread_p[k] * burning, dr, dc)
        roll = self.rng.random(self.shape)
        newly = (self.state == UNBURNED) & (roll < 1.0 - no_ignition)

        # Existing fires age and burn out; new fires start next tick
        self._burn_timer[burning] += 1
        self.state[burning & (self._burn_timer >= self._burn_duration)] = BURNED
        self.state[newly] = BURNING
        self._burn_timer[newly] = 0
        self._ever_ignited |= newly

        self.tick += 1
        self._check_extinguished()

    # ------------------------------------------------------------------
    # Read-only inspection (used by optimizer.py / app.py). These never touch
    # self.rng or self.state, so calling them cannot change a run's outcome.
    # ------------------------------------------------------------------
    def ignition_probability(self) -> np.ndarray:
        """P(cell ignites on the next step()) given the current burning cells.
        Exactly the probability step() uses; only meaningful for UNBURNED cells
        (0 is returned for every other state)."""
        burning = self.state == BURNING
        no_ignition = np.ones(self.shape)
        for k, (dr, dc) in enumerate(NEIGHBORS):
            no_ignition *= 1.0 - _shift(self._spread_p[k] * burning, dr, dc)
        p = 1.0 - no_ignition
        p[self.state != UNBURNED] = 0.0
        return p

    def spread_potential(self) -> np.ndarray:
        """Expected number of currently-UNBURNED neighbours a cell would ignite in
        one tick if it were burning (sum of its outgoing spread probabilities)."""
        unburned = (self.state == UNBURNED).astype(float)
        out = np.zeros(self.shape)
        for k, (dr, dc) in enumerate(NEIGHBORS):
            out += self._spread_p[k] * _shift(unburned, -dr, -dc)  # target on source index
        return out

    def burn_ticks_remaining(self) -> np.ndarray:
        """Ticks each cell has left to burn: remaining time for BURNING cells, full
        burn duration for UNBURNED cells, 0 for BURNED/CONTAINED."""
        out = np.where(self.state == UNBURNED, self._burn_duration, 0)
        burning = self.state == BURNING
        out[burning] = np.maximum(self._burn_duration[burning] - self._burn_timer[burning], 1)
        return out.astype(float)

    def nearest_ignitable_cell(self, r: int, c: int) -> tuple[int, int] | None:
        """The UNBURNED cell closest to (r, c) (clamped into the grid), or None."""
        r = int(np.clip(r, 0, self.shape[0] - 1))
        c = int(np.clip(c, 0, self.shape[1] - 1))
        cand = np.argwhere(self.state == UNBURNED)
        if len(cand) == 0:
            return None
        d2 = (cand[:, 0] - r) ** 2 + (cand[:, 1] - c) ** 2
        best = cand[int(np.argmin(d2))]
        return int(best[0]), int(best[1])

    def threat_maps(self) -> dict:
        """Snapshot of live spread risk: {'ignition_probability', 'spread_potential',
        'burn_ticks'} arrays, all shaped like the grid. Read-only."""
        return {
            "ignition_probability": self.ignition_probability(),
            "spread_potential": self.spread_potential(),
            "burn_ticks": self.burn_ticks_remaining(),
        }

    def _check_extinguished(self) -> None:
        if (self._containment_tick is None and self._ever_ignited.any()
                and not (self.state == BURNING).any()):
            self._containment_tick = self.tick

    def run(self, max_ticks: int = 120) -> dict:
        """Step until no cell is burning or the simulation reaches `max_ticks`
        total ticks. Returns get_metrics()."""
        while self.tick < max_ticks and (self.state == BURNING).any():
            self.step()
        return self.get_metrics()

    def get_metrics(self) -> dict:
        """total_burned_cells counts every cell the fire has reached (burned or burning,
        including cells later put out). containment_time_minutes is when the last
        burning cell went out, or None while the fire is still active / never started."""
        cells = int(self._ever_ignited.sum())
        cell_ha = self.params.cell_size_m ** 2 / 10_000.0
        containment = (None if self._containment_tick is None
                       else self._containment_tick * self.params.tick_minutes)
        return {
            "total_burned_cells": cells,
            "total_burned_hectares": cells * cell_ha,
            "containment_time_minutes": containment,
            "active_burning_cells": int((self.state == BURNING).sum()),
            "ticks_elapsed": self.tick,
        }


if __name__ == "__main__":
    from data_pipeline import load_and_clean

    folder = sys.argv[1] if len(sys.argv) > 1 else "data"
    clean_data, _ = load_and_clean(folder)

    sim = WildfireSimulator(clean_data, seed=42)
    sim.ignite(32, 32)
    metrics = sim.run(max_ticks=120)

    print("Baseline run (no suppression, seed=42, ignition at (32, 32))")
    for key, value in metrics.items():
        print(f"  {key:26s} {value}")
