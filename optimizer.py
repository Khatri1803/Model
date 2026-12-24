"""Multi-agent firefighting dispatch: naive baseline vs risk-aware optimized strategy.

Both strategies run in the SAME simulator (same seed, same ignition cell, same fleet
and starting positions), and obey the SAME unit rules. Only the target-selection
policy differs, so any difference in outcome comes from the dispatch decisions.

Unit rules (per tick, units processed in unit_id order, before the fire spreads)
    1. the policy assigns each unit a target cell
    2. the unit moves toward it: up to `speed` cells of path length per tick
       (8-directional steps; a diagonal step costs sqrt(2) cells)
    3. once within ACTION_RANGE cells (Chebyshev) of the target, and off cooldown with
       capacity left, it suppresses the target: simulator.apply_suppression(r, c)
       - UNBURNED cell -> becomes a firebreak; BURNING cell -> is put out
       - each action uses 1 unit of capacity, then the unit rests `cooldown_ticks` ticks
    One cell = 100 m = 0.1 km (used for travel distance).

Strategies
    baseline_strategy  : every idle unit drives to the NEAREST burning cell. No
                         coordination, so several units can pile onto the same cell.
    optimized_strategy : each tick, scores every burning cell and every unburned cell
                         about to catch fire by the expected number of cells it would
                         still burn (from the simulator's own spread probabilities),
                         weights that by the predictor's risk_map, discounts by how
                         long the unit needs to get there, then assigns units greedily
                         to distinct targets, penalizing targets that crowd together.

Because the simulator draws its random numbers identically each tick, runs with the
same seed see the same "luck", which makes the comparison fair (common random numbers).
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, replace

import numpy as np

from simulator import BURNING, UNBURNED, SimParams, WildfireSimulator

ACTION_RANGE = 1          # a unit can suppress cells within this Chebyshev distance
DEFAULT_IGNITION = (32, 32)
DEFAULT_SEED = 42
DEFAULT_MAX_TICKS = 120


# --------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------
@dataclass
class FireUnit:
    unit_id: int
    r: int                       # current row
    c: int                       # current column
    speed: float = 3.0           # cells of path length per tick (3 cells = 0.3 km per 10 min = 1.8 km/h)
    capacity: int = 25           # suppression actions (water loads) left
    cooldown_ticks: int = 1      # ticks the unit must rest after an action
    cooldown_left: int = 0
    target: tuple | None = None  # (row, col) currently assigned
    distance_cells: float = 0.0  # total path length travelled so far
    actions_used: int = 0

    @property
    def position(self) -> tuple[int, int]:
        return (self.r, self.c)

    @property
    def ready(self) -> bool:
        return self.capacity > 0 and self.cooldown_left == 0


def make_fleet(shape: tuple[int, int], n_units: int = 6, speed: float = 3.0,
               capacity: int = 25, cooldown_ticks: int = 1,
               radius_frac: float = 0.45) -> list[FireUnit]:
    """Units start evenly spaced on a ring around the grid centre (deterministic)."""
    rows, cols = shape
    cr, cc = (rows - 1) / 2, (cols - 1) / 2
    units = []
    for k in range(n_units):
        angle = 2 * math.pi * k / n_units
        r = int(round(np.clip(cr - radius_frac * (rows - 1) * math.cos(angle), 0, rows - 1)))
        c = int(round(np.clip(cc + radius_frac * (cols - 1) * math.sin(angle), 0, cols - 1)))
        units.append(FireUnit(k, r, c, speed=speed, capacity=capacity,
                              cooldown_ticks=cooldown_ticks))
    return units


def _fresh_fleet(fleet: list[FireUnit] | None, shape: tuple[int, int]) -> list[FireUnit]:
    """A private, reset copy of the fleet so every strategy starts identically."""
    if fleet is None:
        return make_fleet(shape)
    return [replace(u, target=None, cooldown_left=0, distance_cells=0.0, actions_used=0)
            for u in fleet]


# --------------------------------------------------------------------------
# Target-selection policies
# --------------------------------------------------------------------------
def _baseline_policy(sim: WildfireSimulator, units: list[FireUnit], risk_map=None) -> None:
    """Naive: each unit without a (still burning) target goes to the nearest burning cell."""
    burning = np.argwhere(sim.state == BURNING)
    for u in units:
        if u.capacity <= 0 or len(burning) == 0:
            u.target = None
            continue
        if u.target is not None and sim.state[u.target] == BURNING:
            continue                                   # keep going to the same cell
        d2 = (burning[:, 0] - u.r) ** 2 + (burning[:, 1] - u.c) ** 2
        u.target = tuple(int(v) for v in burning[int(np.argmin(d2))])


def _target_values(sim: WildfireSimulator, risk_map: np.ndarray | None,
                   risk_weight: float) -> np.ndarray:
    """Expected number of cells each candidate would still burn if left alone (0 = not a candidate).

      BURNING cell  : spread_potential * ticks_left      (future ignitions it will cause)
      UNBURNED cell : P(ignites next tick) * (1 + spread_potential * burn_ticks)
                      (itself plus what it would go on to ignite), only cells next to fire
    scaled by (1 + risk_weight * normalised risk_map) so historically riskier terrain wins ties.
    """
    maps = sim.threat_maps()
    onward = maps["spread_potential"] * maps["burn_ticks"]
    value = np.zeros(sim.shape)
    burning = sim.state == BURNING
    value[burning] = onward[burning]
    p = maps["ignition_probability"]
    threatened = (sim.state == UNBURNED) & (p > 0)
    value[threatened] = (p * (1.0 + onward))[threatened]
    if risk_map is not None and risk_weight:
        top = float(np.max(risk_map))
        if top > 0:
            value *= 1.0 + risk_weight * (risk_map / top)
    return value


def _optimized_policy(sim: WildfireSimulator, units: list[FireUnit], risk_map=None, *,
                      risk_weight: float = 0.3, min_value: float = 0.1,
                      stickiness: float = 0.25, crowd_radius: int = 2,
                      crowd_penalty: float = 0.6) -> None:
    """Greedy assignment of units to distinct, high-impact, reachable targets."""
    active = [u for u in units if u.capacity > 0]
    for u in units:
        if u.capacity <= 0:
            u.target = None
    value = _target_values(sim, risk_map, risk_weight)
    cand = np.argwhere(value >= min_value)             # worth spending an action on
    if len(cand) == 0 or not active:
        for u in active:
            u.target = None
        return
    v = value[cand[:, 0], cand[:, 1]]
    index = {(int(r), int(c)): j for j, (r, c) in enumerate(cand)}

    # benefit[u, x] = target value, discounted by travel time (ticks until in range)
    ur = np.array([u.r for u in active], float)[:, None]
    uc = np.array([u.c for u in active], float)[:, None]
    speed = np.array([u.speed for u in active], float)[:, None]
    dist = np.hypot(cand[None, :, 0] - ur, cand[None, :, 1] - uc)
    eta = np.ceil(np.maximum(dist - ACTION_RANGE, 0.0) / speed)
    benefit = v[None, :] / (1.0 + eta)
    for i, u in enumerate(active):                     # avoid dithering between targets
        j = index.get(u.target) if u.target is not None else None
        if j is not None:
            benefit[i, j] *= 1.0 + stickiness

    for u in active:
        u.target = None
    for _ in range(len(active)):
        flat = int(np.argmax(benefit))
        i, j = divmod(flat, benefit.shape[1])
        if benefit[i, j] <= 0:
            break
        active[i].target = (int(cand[j, 0]), int(cand[j, 1]))
        near = np.maximum(np.abs(cand[:, 0] - cand[j, 0]),
                          np.abs(cand[:, 1] - cand[j, 1])) <= crowd_radius
        benefit[:, near] *= 1.0 - crowd_penalty        # spread units out along the front
        benefit[:, j] = -1.0                           # one unit per target cell
        benefit[i, :] = -1.0                           # one target per unit


# --------------------------------------------------------------------------
# Shared execution engine
# --------------------------------------------------------------------------
def _unit_turn(sim: WildfireSimulator, u: FireUnit, stats: dict) -> bool:
    """Move toward the target and suppress it if possible. True if the unit acted."""
    t = u.target
    if t is None:
        return False
    if sim.state[t] not in (UNBURNED, BURNING):        # target changed while en route
        u.target = None
        return False

    budget = u.speed
    while max(abs(t[0] - u.r), abs(t[1] - u.c)) > ACTION_RANGE:
        dr, dc = int(np.sign(t[0] - u.r)), int(np.sign(t[1] - u.c))
        cost = math.hypot(dr, dc)
        if cost > budget + 1e-9:
            break
        u.r += dr
        u.c += dc
        budget -= cost
        u.distance_cells += cost

    in_range = max(abs(t[0] - u.r), abs(t[1] - u.c)) <= ACTION_RANGE
    if in_range and u.ready:
        was_burning = sim.state[t] == BURNING
        if sim.apply_suppression(*t):
            u.capacity -= 1
            u.actions_used += 1
            u.cooldown_left = u.cooldown_ticks
            u.target = None
            stats["on_burning" if was_burning else "on_unburned"] += 1
            return True
    return False


def _run_strategy(name: str, policy, data: dict, risk_map, seed: int, ignition: tuple,
                  max_ticks: int, fleet: list[FireUnit] | None,
                  sim_params: SimParams | None, on_tick=None) -> dict:
    """on_tick(sim, units), if given, is called once before the first tick and after
    every tick (read-only observer for visualisation; does not affect the run)."""
    sim = WildfireSimulator(data, seed=seed, params=sim_params)
    if risk_map is not None and np.shape(risk_map) != sim.shape:
        raise ValueError(f"risk_map has shape {np.shape(risk_map)}, expected {sim.shape}")
    if not sim.ignite(*ignition):
        raise ValueError(f"cannot ignite {ignition}: cell is not UNBURNED (too wet?)")
    units = _fresh_fleet(fleet, sim.shape)
    stats = {"on_burning": 0, "on_unburned": 0}
    if on_tick is not None:
        on_tick(sim, units)

    while sim.tick < max_ticks and (sim.state == BURNING).any():
        policy(sim, units, risk_map)
        acted = [_unit_turn(sim, u, stats) for u in units]
        for u, did in zip(units, acted):               # rest ticks count down when not acting
            if not did and u.cooldown_left > 0:
                u.cooldown_left -= 1
        if not (sim.state == BURNING).any():           # fire put out by suppression
            if on_tick is not None:
                on_tick(sim, units)
            break
        sim.step()
        if on_tick is not None:
            on_tick(sim, units)

    metrics = sim.get_metrics()
    km_per_cell = sim.params.cell_size_m / 1000.0
    metrics.update(
        strategy=name,
        total_unit_travel_distance_km=sum(u.distance_cells for u in units) * km_per_cell,
        total_resources_used=sum(u.actions_used for u in units),
        actions_on_burning_cells=stats["on_burning"],
        actions_on_unburned_cells=stats["on_unburned"],
    )
    return metrics


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def baseline_strategy(data: dict, risk_map: np.ndarray | None = None, *,
                      seed: int = DEFAULT_SEED, ignition: tuple = DEFAULT_IGNITION,
                      max_ticks: int = DEFAULT_MAX_TICKS,
                      fleet: list[FireUnit] | None = None,
                      sim_params: SimParams | None = None, on_tick=None) -> dict:
    """Naive dispatch: units go to the nearest burning cell. Returns the run's metrics."""
    return _run_strategy("baseline", _baseline_policy, data, risk_map, seed, ignition,
                         max_ticks, fleet, sim_params, on_tick)


def optimized_strategy(data: dict, risk_map: np.ndarray | None = None, *,
                       seed: int = DEFAULT_SEED, ignition: tuple = DEFAULT_IGNITION,
                       max_ticks: int = DEFAULT_MAX_TICKS,
                       fleet: list[FireUnit] | None = None,
                       sim_params: SimParams | None = None,
                       risk_weight: float = 0.3, on_tick=None) -> dict:
    """Priority-based dispatch (see module docstring). Returns the run's metrics."""
    def policy(sim, units, rm):
        _optimized_policy(sim, units, rm, risk_weight=risk_weight)
    return _run_strategy("optimized", policy, data, risk_map, seed, ignition,
                         max_ticks, fleet, sim_params, on_tick)


# metric -> name of its "% reduction" entry (positive = optimized is lower/better)
_REDUCTIONS = {
    "total_burned_hectares": "burned_area_reduction_pct",
    "containment_time_minutes": "containment_time_reduction_pct",
    "active_burning_cells": "active_burning_cells_reduction_pct",
    "ticks_elapsed": "ticks_elapsed_reduction_pct",
    "total_unit_travel_distance_km": "travel_distance_reduction_pct",
    "total_resources_used": "resources_used_reduction_pct",
}


def compute_improvement(baseline: dict, optimized: dict) -> dict:
    """Percent reduction of optimized vs baseline for each lower-is-better metric.
    Positive = optimized is better (lower); negative = optimized used/burned more.
    None when it cannot be computed (baseline value is 0, or a fire was never contained)."""
    out = {}
    for key, name in _REDUCTIONS.items():
        b, o = baseline[key], optimized[key]
        out[name] = None if (b is None or o is None or b == 0) else 100.0 * (b - o) / b
    out["burned_hectares_saved"] = baseline["total_burned_hectares"] - optimized["total_burned_hectares"]
    return out


def compare_strategies(data: dict, risk_map: np.ndarray | None = None, **kwargs) -> dict:
    """Run both strategies under identical conditions.
    kwargs: seed, ignition, max_ticks, fleet, sim_params (risk_weight goes to optimized only)."""
    risk_weight = kwargs.pop("risk_weight", 0.3)
    base = baseline_strategy(data, risk_map, **kwargs)
    opt = optimized_strategy(data, risk_map, risk_weight=risk_weight, **kwargs)
    return {"baseline": base, "optimized": opt, "improvement": compute_improvement(base, opt)}


def evaluate_over_seeds(data: dict, risk_map: np.ndarray | None = None,
                        seeds=range(20), **kwargs) -> dict:
    """Repeat the comparison on many seeds: one seed can be lucky either way."""
    base_ha, opt_ha = [], []
    for s in seeds:
        res = compare_strategies(data, risk_map, seed=s, **kwargs)
        base_ha.append(res["baseline"]["total_burned_hectares"])
        opt_ha.append(res["optimized"]["total_burned_hectares"])
    base_ha, opt_ha = np.array(base_ha), np.array(opt_ha)
    return {
        "n_seeds": len(base_ha),
        "mean_baseline_hectares": float(base_ha.mean()),
        "mean_optimized_hectares": float(opt_ha.mean()),
        "mean_burned_area_reduction_pct": float(100 * (base_ha.mean() - opt_ha.mean()) / base_ha.mean())
                                           if base_ha.mean() > 0 else None,
        "optimized_better": int((opt_ha < base_ha).sum()),
        "tied": int((opt_ha == base_ha).sum()),
        "optimized_worse": int((opt_ha > base_ha).sum()),
    }


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def _fmt(value, unit: str = "") -> str:
    if value is None:
        return "not contained"
    if isinstance(value, float):
        return f"{value:,.1f}{unit}"
    return f"{value:,}{unit}"


def print_comparison(result: dict) -> None:
    b, o, imp = result["baseline"], result["optimized"], result["improvement"]
    rows = [  # label, metric key, unit, improvement key
        ("Burned cells", "total_burned_cells", "", None),
        ("Burned area (ha)", "total_burned_hectares", "", "burned_area_reduction_pct"),
        ("Containment time (min)", "containment_time_minutes", "", "containment_time_reduction_pct"),
        ("Active burning cells (end)", "active_burning_cells", "", "active_burning_cells_reduction_pct"),
        ("Ticks elapsed", "ticks_elapsed", "", "ticks_elapsed_reduction_pct"),
        ("Unit travel (km)", "total_unit_travel_distance_km", "", "travel_distance_reduction_pct"),
        ("Resources used (actions)", "total_resources_used", "", "resources_used_reduction_pct"),
        ("  on burning cells", "actions_on_burning_cells", "", None),
        ("  on unburned cells (breaks)", "actions_on_unburned_cells", "", None),
    ]
    line = "-" * 72
    print(line)
    print(f"{'Metric':30s}{'Baseline':>14s}{'Optimized':>14s}{'Reduction':>13s}")
    print(line)
    for label, key, unit, imp_key in rows:
        pct = imp.get(imp_key) if imp_key else None
        pct_txt = "" if imp_key is None else ("n/a" if pct is None else f"{pct:+.1f}%")
        print(f"{label:30s}{_fmt(b[key], unit):>14s}{_fmt(o[key], unit):>14s}{pct_txt:>13s}")
    print(line)
    print(f"Hectares saved by optimized strategy: {imp['burned_hectares_saved']:+,.1f}")
    print("Reduction: positive = optimized is lower (better); negative = optimized used/burned more.")


if __name__ == "__main__":
    from data_pipeline import load_and_clean
    from predictor import train_and_predict

    folder = sys.argv[1] if len(sys.argv) > 1 else "data"
    arrays, _ = load_and_clean(folder)
    risk_map, pm = train_and_predict(arrays)

    t0 = time.perf_counter()
    result = compare_strategies(arrays, risk_map, seed=DEFAULT_SEED, ignition=DEFAULT_IGNITION)
    fleet = make_fleet(risk_map.shape)

    print("FIREFIGHTING DISPATCH: BASELINE vs OPTIMIZED")
    print(f"Same seed ({DEFAULT_SEED}), ignition {DEFAULT_IGNITION}, {DEFAULT_MAX_TICKS} ticks max; "
          f"{len(fleet)} units x {fleet[0].capacity} actions, speed {fleet[0].speed:g} cells/tick, "
          f"cooldown {fleet[0].cooldown_ticks} tick")
    roc = pm["roc_auc"]
    print("Risk map: " + (f"random forest, hold-out ROC-AUC "
                          f"{'n/a' if roc is None else f'{roc:.2f}'}" if pm["trained"]
                          else f"heuristic fallback ({pm['fallback_reason'][:40]}...)"))
    print_comparison(result)

    multi = evaluate_over_seeds(arrays, risk_map, seeds=range(20))
    print(f"\nRobustness over {multi['n_seeds']} seeds (0-19): mean burned area "
          f"{multi['mean_baseline_hectares']:,.0f} ha -> {multi['mean_optimized_hectares']:,.0f} ha "
          f"({multi['mean_burned_area_reduction_pct']:+.1f}%); optimized better in "
          f"{multi['optimized_better']}, tied in {multi['tied']}, worse in {multi['optimized_worse']}")
    print(f"(runtime {time.perf_counter() - t0:.1f}s)")
