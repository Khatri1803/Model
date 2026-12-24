"""Firefighting units, dispatch strategies and containment evaluation for the organiser
datasets. Units keep the operational constraints of resources.csv unchanged:

    speed_m_per_min  -> cells of travel per 10-minute step (diagonal steps cost sqrt 2)
    capacity_cells   -> cells one load can treat (each treated cell also costs one cell of
                        movement: the crew works along the line)
    cooldown_min     -> steps to refill once a load is used up (no work during refill)

Treating a cell: an unburned cell becomes a firebreak (can no longer ignite); a burning
cell is put out (it counts as burned, but stops spreading).

Strategies (same units, same weather, same random numbers):
    baseline   each unit heads for the nearest burning cell and treats it ("attack the fire")
    optimized  cells are scored by expected damage avoided (ignition probability x onward
               spread, or a burning cell's remaining spread), discounted by travel time;
               units are assigned greedily to distinct high-value clusters, spread along
               the front, and treat up to their load per trip.

Two uses:
    run_containment(...)  full scenario, the state is known (Mission 01 core metrics)
    plan_checkpoint(...)  60-minute plan at a Blackout checkpoint, scored on the
                          assimilated ensemble, so the decision accounts for uncertainty
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ooty_data import Dataset, Unit
from ooty_model import B, NEIGHBORS, S, U, X, Ensemble, shift


@dataclass
class Crew:
    unit_id: str
    r: int
    c: int
    speed: float
    capacity: int
    cooldown_ticks: int
    load: int = 0
    cooldown_left: int = 0
    queue: list = field(default_factory=list)
    distance_cells: float = 0.0
    cells_treated: int = 0
    refills: int = 0

    @classmethod
    def from_unit(cls, u: Unit) -> "Crew":
        return cls(u.unit_id, u.row, u.col, u.speed_cells, u.capacity, u.cooldown_ticks,
                   load=u.capacity)

    @property
    def ready(self) -> bool:
        return self.cooldown_left == 0 and self.load > 0


def _treatable(ens: Ensemble, r: int, c: int) -> bool:
    st = ens.status[:, r, c]
    return bool(((st == U) | (st == B)).any())


def _treat(ens: Ensemble, r: int, c: int):
    st = ens.status[:, r, c]
    ens.status[:, r, c] = np.where(st == U, S, np.where(st == B, X, st))


def advance_crews(ens: Ensemble, crews: list[Crew]) -> None:
    """One 10-minute step of movement and work for every crew (before the fire step)."""
    H, W = ens.status.shape[1:]
    for u in crews:
        if u.cooldown_left > 0:
            u.cooldown_left -= 1
            if u.cooldown_left == 0:
                u.load = u.capacity
                u.refills += 1
            continue
        budget = u.speed
        while u.queue and budget > 1e-9:
            r, c = u.queue[0]
            if not _treatable(ens, r, c):
                u.queue.pop(0)
                continue
            if max(abs(r - u.r), abs(c - u.c)) > 1:            # travel toward it
                dr, dc = int(np.sign(r - u.r)), int(np.sign(c - u.c))
                cost = math.hypot(dr, dc)
                if cost > budget:
                    break
                u.r, u.c = min(max(u.r + dr, 0), H - 1), min(max(u.c + dc, 0), W - 1)
                u.distance_cells += cost
                budget -= cost
                continue
            if u.load <= 0 or budget < 1.0:
                break
            _treat(ens, r, c)
            u.queue.pop(0)
            u.load -= 1
            u.cells_treated += 1
            budget -= 1.0
            if u.load == 0:
                u.cooldown_left = u.cooldown_ticks
                u.queue = []
                break


# --------------------------------------------------------------------------
# Value of treating each cell (expected damage avoided)
# --------------------------------------------------------------------------
def cell_values(ens: Ensemble, P: np.ndarray, burn_ticks: int) -> np.ndarray:
    """Ensemble-weighted expected cells saved by treating each cell now."""
    unb = (ens.status == U).astype(np.float32)
    potential = np.zeros(ens.status.shape, np.float32)          # onward ignitions if it burned
    for k, (dr, dc) in enumerate(NEIGHBORS):
        potential += P[k] * shift(unb, -dr, -dc)
    p_ign = ens.ignition_probability(P)
    onward = potential * burn_ticks
    # A burning cell's value counts the same thing as an unburned cell's: every neighbour
    # it would ignite *plus that neighbour's own onward spread*. Counting only the first
    # ring undervalued direct attack and lost small fires to the nearest-fire baseline.
    saved_if_spared = unb * (1.0 + onward)
    reach = np.zeros(ens.status.shape, np.float32)
    for k, (dr, dc) in enumerate(NEIGHBORS):
        reach += P[k] * shift(saved_if_spared, -dr, -dc)
    left = np.maximum(burn_ticks - ens.timer, 1)
    v = np.where(ens.status == U, p_ign * (1.0 + onward),
                 np.where(ens.status == B, reach * left, 0.0))
    return ens.mean(v) if ens.n > 1 else v[0]


def _clusters(value: np.ndarray, crews: list[Crew], horizon_steps: int | None,
              min_value: float = 0.05, crowd_radius: int = 2, crowd_penalty: float = 0.6,
              burning: np.ndarray | None = None):
    """Greedy: each ready crew gets the best (value / (1 + travel steps)) target, then its
    load is filled with the highest-value cells within 2 cells of that target."""
    cand = np.argwhere(value >= min_value)
    plans = {}
    if len(cand) == 0:
        return plans
    v = value[cand[:, 0], cand[:, 1]].astype(float)
    free = [u for u in crews if u.cooldown_left == 0 and u.load > 0]
    benefit = np.empty((len(free), len(cand)))
    for i, u in enumerate(free):
        d = np.maximum(np.abs(cand[:, 0] - u.r), np.abs(cand[:, 1] - u.c)).astype(float)
        eta = np.ceil(np.maximum(d - 1, 0) / u.speed)
        benefit[i] = v / (1.0 + eta)
        if horizon_steps is not None:
            benefit[i, eta >= horizon_steps] = 0.0
    taken = np.zeros(len(cand), bool)
    for _ in range(len(free)):
        i, j = np.unravel_index(int(np.argmax(benefit)), benefit.shape)
        if benefit[i, j] <= 0:
            break
        u = free[i]
        r0, c0 = cand[j]
        near = (np.maximum(np.abs(cand[:, 0] - r0), np.abs(cand[:, 1] - c0)) <= 2) & ~taken
        order = np.flatnonzero(near)[np.argsort(-v[near])][:u.load]
        cells = [(int(cand[k, 0]), int(cand[k, 1])) for k in order]
        # Put out burning cells first (each one stops all of its spread), then cut the
        # firebreak; within each group work outward from the crew.
        cells.sort(key=lambda rc: (burning is None or burning[rc] < 0.5,
                                   max(abs(rc[0] - u.r), abs(rc[1] - u.c))))
        plans[u.unit_id] = cells
        taken[order] = True
        crowd = np.maximum(np.abs(cand[:, 0] - r0), np.abs(cand[:, 1] - c0)) <= crowd_radius
        benefit[:, crowd] *= 1.0 - crowd_penalty
        benefit[:, taken] = -1.0
        benefit[i, :] = -1.0
    # Staging: a crew left without a cluster (a young fire has few valuable cells) still
    # moves toward the best cell for it, so it is on scene when the fire grows instead of
    # waiting at base. Replanning each step updates its target while it travels.
    for i, u in enumerate(free):
        if u.unit_id in plans:
            continue
        d = np.maximum(np.abs(cand[:, 0] - u.r), np.abs(cand[:, 1] - u.c)).astype(float)
        j = int(np.argmax(v / (1.0 + np.ceil(np.maximum(d - 1, 0) / u.speed))))
        if horizon_steps is None or np.ceil(max(d[j] - 1, 0) / u.speed) < horizon_steps:
            plans[u.unit_id] = [(int(cand[j, 0]), int(cand[j, 1]))]
    return plans


def optimized_policy(ens, P, crews, burn_ticks, horizon_steps=None):
    # Replan every ready crew each step: a plan made when the fire was one cell is stale by
    # the time the crew arrives (the baseline also re-targets every step).
    for u in crews:
        u.queue = [q for q in u.queue if _treatable(ens, *q)]
    idle = [u for u in crews if u.ready]
    if idle:
        burning = ens.mean(ens.status == B) if ens.n > 1 else (ens.status[0] == B).astype(float)
        plans = _clusters(cell_values(ens, P, burn_ticks), idle, horizon_steps, burning=burning)
        for u in idle:
            u.queue = plans.get(u.unit_id, [])


def baseline_policy(ens, P, crews, burn_ticks=None, horizon_steps=None):
    burning = ens.mean(ens.status == B) if ens.n > 1 else (ens.status[0] == B).astype(float)
    cells = np.argwhere(burning >= 0.5)
    for u in crews:
        u.queue = [q for q in u.queue if _treatable(ens, *q) and burning[q] >= 0.5]
        if u.queue or len(cells) == 0 or u.load <= 0:
            continue
        d = np.maximum(np.abs(cells[:, 0] - u.r), np.abs(cells[:, 1] - u.c))
        u.queue = [tuple(int(v) for v in cells[int(np.argmin(d))])]


POLICIES = {"baseline": baseline_policy, "optimized": optimized_policy}


# --------------------------------------------------------------------------
# Full scenario (Mission 01 core comparison)
# --------------------------------------------------------------------------
def run_containment(ds: Dataset, kernel_at, scenario_row, strategy: str, seed: int,
                    burn_ticks: int, max_steps: int = 72, record: bool = False) -> dict:
    """One realisation of the scenario with the given strategy. kernel_at(step) gives the
    spread kernel; random numbers depend only on (seed, step) so both strategies face the
    same luck."""
    ens = Ensemble(ds, 1, burn_ticks, seed=seed)
    ens.ignite(int(scenario_row.ign_row), int(scenario_row.ign_col))
    crews = [Crew.from_unit(u) for u in ds.units]
    policy = POLICIES[strategy]
    rng = np.random.default_rng(seed)
    uniforms = rng.random((max_steps, ds.H, ds.W))
    frames, positions, contained_at = [], [], None
    for k in range(max_steps):
        P = kernel_at(k)
        if (ens.status == B).any():
            policy(ens, P, crews, burn_ticks)
            advance_crews(ens, crews)
        if record:
            frames.append(ens.status[0].copy())
            positions.append([(u.unit_id, u.r, u.c, list(u.queue[:1])) for u in crews])
        if not (ens.status == B).any():
            contained_at = k
            break
        ens.step(P, uniforms[k][None])
    affected = int(((ens.status == B) | (ens.status == X)).sum())
    out = {"strategy": strategy, "seed": seed,
           "burned_area_ha": affected * 1.0,                      # 100 m x 100 m = 1 ha
           "containment_time_min": None if contained_at is None else contained_at * 10,
           "still_burning_cells": int((ens.status == B).sum()),
           "unit_travel_km": round(sum(u.distance_cells for u in crews) * 0.1, 2),
           "cells_treated": sum(u.cells_treated for u in crews),
           "refills": sum(u.refills for u in crews),
           "firebreak_cells": int((ens.status == S).sum())}
    if record:
        out["frames"], out["positions"] = frames, positions
    return out


# --------------------------------------------------------------------------
# Blackout checkpoint plan (decision under uncertainty)
# --------------------------------------------------------------------------
def plan_checkpoint(ens: Ensemble, kernel_at, cutoff: int, ds: Dataset, burn_ticks: int,
                    horizon: int = 6, seed: int = 0) -> dict:
    """Plan the next `horizon` steps for all units from their bases, on the assimilated
    ensemble. Each strategy (and doing nothing) is scored on the SAME ensemble members
    and random numbers: expected cells newly affected within the horizon."""
    rng = np.random.default_rng(seed)
    uniforms = rng.random((horizon, ens.n, ds.H, ds.W))
    start_unaffected = ens.status == U
    result = {}
    for name in ("none", "baseline", "optimized"):
        e = ens.copy(seed=seed)
        crews = [Crew.from_unit(u) for u in ds.units]
        plan = None
        for h in range(horizon):
            P = kernel_at(cutoff + h)
            if name != "none":
                POLICIES[name](e, P, crews, burn_ticks, horizon_steps=horizon - h)
                if plan is None:
                    plan = {u.unit_id: list(u.queue) for u in crews}
                advance_crews(e, crews)
            e.step(P, uniforms[h])
        new = start_unaffected & ((e.status == B) | (e.status == X))
        result[name] = {"expected_new_cells": round(float(e.mean(new).sum()), 2),
                        "cells_treated": sum(u.cells_treated for u in crews),
                        "unit_travel_km": round(sum(u.distance_cells for u in crews) * 0.1, 2),
                        "plan": plan}
    return result
