"""Fire-spread model, weather fields, sensor model and ensemble data assimilation
for the organiser datasets (Mission 01 core + The Blackout bonus).

Pieces
  SpreadModel   P(a burning cell ignites one neighbour in the next 10 min), learned from
                historical_transitions.csv (fuel, moisture, slope, wind toward the
                target, distance). Several model families are cross-validated by
                historical scenario and the best is kept.
  WeatherField  wind speed / direction maps for any step, interpolated (inverse distance)
                from the station packets that had ARRIVED by the information cutoff.
                After the cutoff the last known wind persists.
  SensorModel   P(thermal reading | cell unburned / burning / burned out), per sensor
                source, fitted on the labelled CAL01 scenario.
  Ensemble      N stochastic fire realisations (cellular automaton using SpreadModel).
                At every step the thermal packets measured at that step (and already
                available) update each observed cell with Bayes' rule, so the
                ensemble tracks the hidden fire even where sensors go dark.

Grid convention: [row, col], row 0 = north (see ooty_data).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from ooty_data import CELL_M, Dataset

NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
STEPS_PER_HOUR = 6                # 10-minute steps
START_HOUR = 0                    # scenario step 0 = hour 0 of weather.csv (see WeatherField)
FEATURES = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]
U, B, X, S = 0, 1, 2, 3          # unburned, burning, burned out, suppressed (firebreak)
STATES = ("unburned", "burning", "burned")


def shift(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """out[..., r+dr, c+dc] = a[..., r, c] on the last two axes; vacated cells are 0."""
    h, w = a.shape[-2:]
    out = np.zeros_like(a)
    out[..., max(0, dr):min(h, h + dr), max(0, dc):min(w, w + dc)] = \
        a[..., max(0, -dr):min(h, h - dr), max(0, -dc):min(w, w - dc)]
    return out


# ==========================================================================
# Spread model
# ==========================================================================
class SpreadModel:
    CANDIDATES = {
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "logistic_interactions": lambda: make_pipeline(
            StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
            LogisticRegression(max_iter=4000)),
        "gradient_boosting": lambda: HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
            random_state=0),
    }

    def __init__(self):
        self.model = None
        self.name = None
        self.validation: dict = {}

    def fit(self, tr: pd.DataFrame, extra: pd.DataFrame | None = None) -> "SpreadModel":
        """Cross-validate every candidate by historical scenario (5 folds), keep the best by
        log loss, refit it on everything. `extra` rows (e.g. Adaption AI synthetic data)
        are added to the TRAINING folds only, so the scores stay on real data."""
        X, y, g = tr[FEATURES].to_numpy(float), tr["ignited_next_step"].to_numpy(int), \
            tr["scenario_id"].to_numpy()
        results = {}
        for name, make in self.CANDIDATES.items():
            pred = np.zeros(len(y))
            for train, test in GroupKFold(5).split(X, y, g):
                Xt, yt = X[train], y[train]
                if extra is not None and len(extra):
                    Xt = np.vstack([Xt, extra[FEATURES].to_numpy(float)])
                    yt = np.concatenate([yt, extra["ignited_next_step"].to_numpy(int)])
                pred[test] = make().fit(Xt, yt).predict_proba(X[test])[:, 1]
            results[name] = {"log_loss": round(float(log_loss(y, pred)), 4),
                             "brier": round(float(brier_score_loss(y, pred)), 4),
                             "roc_auc": round(float(roc_auc_score(y, pred)), 4)}
        base = float(y.mean())
        results["constant_rate"] = {"log_loss": round(float(log_loss(y, np.full(len(y), base))), 4),
                                    "brier": round(float(brier_score_loss(y, np.full(len(y), base))), 4),
                                    "roc_auc": 0.5}
        self.name = min(self.CANDIDATES, key=lambda k: results[k]["log_loss"])
        Xa, ya = X, y
        if extra is not None and len(extra):
            Xa = np.vstack([X, extra[FEATURES].to_numpy(float)])
            ya = np.concatenate([y, extra["ignited_next_step"].to_numpy(int)])
        self.model = self.CANDIDATES[self.name]().fit(Xa, ya)
        self.validation = {"chosen": self.name, "cv": "5-fold, grouped by historical scenario",
                           "n_rows": int(len(y)), "positive_rate": round(base, 4),
                           "extra_training_rows": 0 if extra is None else int(len(extra)),
                           "candidates": results}
        if self.name.startswith("logistic") and self.name == "logistic":
            lr = self.model[-1]
            scale = self.model[0].scale_
            self.validation["coefficients_per_unit"] = {
                f: round(float(c / s), 4) for f, c, s in zip(FEATURES, lr.coef_[0], scale)}
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


def kernel(ds: Dataset, spread: SpreadModel, ws: np.ndarray, wdir_from: np.ndarray,
           fuel_scale: np.ndarray | None = None) -> np.ndarray:
    """(8, H, W): P[d, r, c] = probability that burning cell (r, c) ignites its neighbour
    (r+dr, c+dc) within one step. Out-of-grid or non-burnable targets get 0."""
    H, W = ds.H, ds.W
    wind_to = np.radians((wdir_from + 180.0) % 360.0)
    feats, valid = [], []
    for dr, dc in NEIGHBORS:
        tgt = lambda a: shift(a, -dr, -dc)                  # target value on the source index
        inside = tgt(np.ones((H, W))) > 0
        dist = CELL_M * np.hypot(dr, dc)
        slope = np.degrees(np.arctan((tgt(ds.elevation) - ds.elevation) / dist))
        bearing = np.arctan2(dc, -dr)                       # compass bearing of this direction
        toward = ws * np.cos(bearing - wind_to)
        fuel = tgt(ds.fuel)
        feats.append(np.column_stack([fuel.ravel(), tgt(ds.moisture).ravel(), slope.ravel(),
                                      toward.ravel(), np.full(H * W, dist)]))
        valid.append(inside & (tgt(ds.burnable.astype(float)) > 0))
    p = spread.predict(np.vstack(feats)).reshape(8, H, W)
    return np.where(np.stack(valid), p, 0.0)


# ==========================================================================
# Weather
# ==========================================================================
class WeatherField:
    """Wind maps from the station packets of one scenario, using only packets with
    available_step <= cutoff. wind(step) gives (speed m/s, direction FROM degrees)."""

    def __init__(self, ds: Dataset, scenario: str, cutoff: int, power: float = 2.0):
        w = ds.weather[(ds.weather.scenario_id == scenario) & (ds.weather.available_step <= cutoff)]
        self.cutoff = cutoff
        self.obs = w.sort_values("event_step")
        stations = pd.concat([ds.weather[["station", "row", "col"]],
                              ds.climatology[["station", "row", "col"]] if len(ds.climatology) else None]
                             ).drop_duplicates("station").set_index("station")
        self.stations = stations
        rr, cc = np.mgrid[0:ds.H, 0:ds.W]
        d2 = (rr.ravel()[:, None] - stations["row"].to_numpy()[None]) ** 2 + \
             (cc.ravel()[:, None] - stations["col"].to_numpy()[None]) ** 2
        self.idw = 1.0 / np.maximum(d2, 0.25) ** (power / 2)          # (cells, stations)
        self.shape = (ds.H, ds.W)
        # Fallback before any packet: the station climatology (mean over hours).
        if len(ds.climatology):
            cl = ds.climatology.copy()
            r = np.radians(cl["wdir"])
            g = cl.assign(s=np.sin(r), c=np.cos(r)).groupby("station")
            self.base_ws = g["ws"].mean().reindex(stations.index)
            self.base_dir = (np.degrees(np.arctan2(g["s"].mean(), g["c"].mean())) % 360
                             ).reindex(stations.index)
        else:
            self.base_ws = pd.Series(np.nan, index=stations.index)
            self.base_dir = pd.Series(np.nan, index=stations.index)
        # Hourly climatology per station (weather.csv) for the forecast window. Scenario
        # step 0 is hour 0: packet temperatures match the climatology best at that offset
        # (MAE 1.3 C, against 1.6 C or more for any other start hour).
        self.clim_ws = self.clim_dir = None
        if len(ds.climatology):
            cl = ds.climatology
            self.clim_ws = cl.pivot_table(index="station", columns="hour", values="ws").reindex(stations.index)
            r = np.radians(cl["wdir"])
            cs = cl.assign(s=np.sin(r), c=np.cos(r)).pivot_table(index="station", columns="hour",
                                                                  values=["s", "c"])
            self.clim_dir = (np.degrees(np.arctan2(cs["s"], cs["c"])) % 360).reindex(stations.index)
        self._cache: dict = {}

    def _clim_at(self, table, steps: pd.Series, circular: bool) -> pd.Series:
        """Climatology per station at fractional hours (linear between hourly values)."""
        t = steps.astype(float) / STEPS_PER_HOUR + START_HOUR
        h0 = np.floor(t).astype(int) % 24
        f = (t - np.floor(t)).to_numpy()
        h1 = (h0 + 1) % 24
        rows = np.arange(len(table))
        cols = {h: k for k, h in enumerate(table.columns)}
        if not all(h in cols for h in set(h0) | set(h1)):
            return pd.Series(np.nan, index=table.index)
        a = table.to_numpy()[rows, [cols[h] for h in h0]]
        b = table.to_numpy()[rows, [cols[h] for h in h1]]
        if circular:
            d = (b - a + 180) % 360 - 180
            return pd.Series((a + f * d) % 360, index=table.index)
        return pd.Series((1 - f) * a + f * b, index=table.index)

    def _diurnal(self, table, step: int, col: str, circular: bool) -> pd.Series:
        """Climatological change per station from its last observation to `step`."""
        if table is None:
            return pd.Series(0.0, index=self.stations.index)
        o = self.obs[(self.obs.event_step <= self.cutoff) & self.obs[col].notna()]
        ref = o.groupby("station").event_step.last().reindex(table.index).fillna(self.cutoff)
        d = self._clim_at(table, pd.Series(float(step), index=table.index), circular) \
            - self._clim_at(table, ref, circular)
        if circular:
            d = (d + 180) % 360 - 180
        return d.fillna(0.0)

    def _latest(self, step: int, col: str) -> pd.Series:
        o = self.obs[(self.obs.event_step <= step) & self.obs[col].notna()]
        return o.groupby("station")[col].last().reindex(self.stations.index)

    def _interp(self, values: pd.Series, circular: bool) -> np.ndarray:
        v = values.to_numpy(float)
        ok = ~np.isnan(v)
        if not ok.any():
            return np.full(self.shape, np.nan)
        w = self.idw[:, ok]
        if circular:
            r = np.radians(v[ok])
            s, c = w @ np.sin(r), w @ np.cos(r)
            return (np.degrees(np.arctan2(s, c)) % 360).reshape(self.shape)
        return ((w @ v[ok]) / w.sum(1)).reshape(self.shape)

    def wind(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        """Observed wind up to the cutoff. After it: the last observation per station plus
        the climatological change between hours (persistence + daily cycle). On held-out
        packets in the 60-minute window after each checkpoint this cuts wind-speed error
        from 1.00 to 0.81 m/s and direction error from 36.1 to 34.8 degrees against plain
        persistence (1,381 packets, all scenarios)."""
        step = int(step)
        if step not in self._cache:
            at = min(step, self.cutoff)
            ws = self._latest(at, "ws").fillna(self.base_ws)
            wd = self._latest(at, "wdir").fillna(self.base_dir)
            if step >= self.cutoff and self.cutoff < 10 ** 5:     # forecast window only
                ws = (ws + self._diurnal(self.clim_ws, step, "ws", False)).clip(lower=0)
                wd = (wd + self._diurnal(self.clim_dir, step, "wdir", True)) % 360
            sp, di = self._interp(ws, False), self._interp(wd, True)
            sp = np.nan_to_num(sp, nan=float(np.nanmean(self.base_ws)) if self.base_ws.notna().any() else 5.0)
            di = np.nan_to_num(di, nan=90.0)
            self._cache[step] = (sp, di)
        return self._cache[step]


# ==========================================================================
# Sensors
# ==========================================================================
class SensorModel:
    """Histogram likelihood P(value bin | state) per source, shrunk toward the pooled
    histogram of all sources (so a sparse source still gets a sensible model)."""

    def __init__(self, bins: int = 10, shrink: float = 50.0, smooth: float = 1.0):
        self.edges = np.linspace(0, 1, bins + 1)
        self.bins, self.shrink, self.smooth = bins, shrink, smooth
        self.table: dict = {}

    def _bin(self, v):
        return np.clip(np.digitize(v, self.edges[1:-1]), 0, self.bins - 1)

    def fit(self, values, sources, states) -> "SensorModel":
        values, sources, states = map(np.asarray, (values, sources, states))
        b = self._bin(values)

        def hist(mask):
            h = np.zeros((3, self.bins))
            np.add.at(h, (states[mask], b[mask]), 1)
            return h
        pooled = hist(np.ones(len(b), bool)) + self.smooth
        pooled /= pooled.sum(1, keepdims=True)
        self.table = {"*": np.log(pooled)}
        for s in np.unique(sources):
            h = hist(sources == s)
            prob = (h + self.shrink * pooled) / (h.sum(1, keepdims=True) + self.shrink)
            self.table[s] = np.log(prob)
        self.counts = {s: int((sources == s).sum()) for s in np.unique(sources)}
        return self

    def loglik(self, values, sources) -> np.ndarray:
        """(n, 3) log-likelihood of each reading under unburned / burning / burned."""
        b = self._bin(np.asarray(values))
        out = np.empty((len(b), 3))
        for i, (bi, s) in enumerate(zip(b, sources)):
            out[i] = self.table.get(s, self.table["*"])[:, bi]
        return out


def labelled_packets(ds: Dataset, scenario: str, cutoffs: list[int]) -> pd.DataFrame:
    """CAL packets with a known true state at their measurement step.
    Exact checkpoint steps give all three states; between checkpoints the truth is still
    known for cells unaffected at a LATER checkpoint (unburned) and for cells already
    burned out at an EARLIER checkpoint (burned)."""
    th = ds.thermal[ds.thermal.scenario_id == scenario]
    lab = np.full(len(th), -1)
    r, c, e = th["row"].to_numpy(), th["col"].to_numpy(), th["event_step"].to_numpy()
    for k in sorted(cutoffs):
        T = ds.truth[(scenario, k)]
        aff, burn = T["affected"][r, c], T["burning"][r, c]
        exact = e == k
        lab[exact] = np.where(aff[exact] == 0, U, np.where(burn[exact] == 1, B, X))
        lab[(lab < 0) & (e < k) & (aff == 0)] = U
        lab[(lab < 0) & (e > k) & (aff == 1) & (burn == 0)] = X
    return th.assign(state=lab)[lab >= 0]


# ==========================================================================
# Ensemble
# ==========================================================================
class Ensemble:
    def __init__(self, ds: Dataset, n: int, burn_ticks: int, seed: int = 0):
        self.ds, self.n, self.D = ds, n, burn_ticks
        self.rng = np.random.default_rng(seed)
        self.status = np.zeros((n, ds.H, ds.W), np.int8)
        self.timer = np.zeros((n, ds.H, ds.W), np.int16)
        self.logw = np.zeros(n)
        self.burnable = ds.burnable

    def copy(self, seed: int | None = None) -> "Ensemble":
        e = Ensemble.__new__(Ensemble)
        e.ds, e.n, e.D, e.burnable = self.ds, self.n, self.D, self.burnable
        e.rng = np.random.default_rng(seed) if seed is not None else self.rng
        e.status, e.timer, e.logw = self.status.copy(), self.timer.copy(), self.logw.copy()
        return e

    def ignite(self, r: int, c: int):
        self.status[:, r, c] = B
        self.timer[:, r, c] = 0

    def ignition_probability(self, P: np.ndarray) -> np.ndarray:
        """P(each cell is ignited this step) for every member. Only the box around the
        burning cells (plus one cell) is computed, in log space."""
        out = np.zeros(self.status.shape, np.float32)
        burning = self.status == B
        any_b = burning.any(0)
        if not any_b.any():
            return out
        rows, cols = np.flatnonzero(any_b.any(1)), np.flatnonzero(any_b.any(0))
        r0, r1 = max(rows[0] - 1, 0), min(rows[-1] + 2, any_b.shape[0])
        c0, c1 = max(cols[0] - 1, 0), min(cols[-1] + 2, any_b.shape[1])
        sub = burning[:, r0:r1, c0:c1]
        logq = np.log1p(-np.minimum(P[:, r0:r1, c0:c1], 0.999999)).astype(np.float32)
        acc = np.zeros(sub.shape, np.float32)
        for k, (dr, dc) in enumerate(NEIGHBORS):
            acc += shift(np.where(sub, logq[k], np.float32(0)), dr, dc)
        out[:, r0:r1, c0:c1] = -np.expm1(acc)
        return out

    def step(self, P: np.ndarray, uniforms: np.ndarray | None = None):
        p = self.ignition_probability(P)
        roll = uniforms if uniforms is not None else self.rng.random(self.status.shape)
        new = (self.status == U) & self.burnable & (roll < p)
        burning = self.status == B
        self.timer[burning] += 1
        self.status[burning & (self.timer >= self.D)] = X
        self.status[new] = B
        self.timer[new] = 0

    def assimilate(self, rows, cols, loglik: np.ndarray, resample_below: float = 0.5) -> float:
        """Particle-filter update. Each member is weighted by how well ITS fire explains the
        readings (loglik: (n_cells, 3), already tempered); members keep physically
        consistent fires. When the effective sample size drops below
        resample_below * n, members are resampled (systematic). Returns the ESS."""
        if len(rows) == 0:
            return self.ess()
        st = self.status[:, rows, cols]
        idx = np.where(st == S, U, np.minimum(st, X)).astype(int)
        self.logw = self.logw + loglik[np.arange(len(rows))[None, :], idx].sum(1)
        ess = self.ess()
        if ess < resample_below * self.n:
            w = self.weights()
            pos = (self.rng.random() + np.arange(self.n)) / self.n
            pick = np.minimum(np.searchsorted(np.cumsum(w), pos), self.n - 1)
            self.status, self.timer = self.status[pick], self.timer[pick]
            self.logw = np.zeros(self.n)
        return ess

    def weights(self) -> np.ndarray:
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def ess(self) -> float:
        w = self.weights()
        return float(1.0 / (w ** 2).sum())

    def mean(self, mask: np.ndarray) -> np.ndarray:
        """Weighted share of members where mask (n, H, W) is true."""
        return np.tensordot(self.weights(), mask.astype(float), axes=1)

    def probabilities(self) -> dict:
        return {"burning": self.mean(self.status == B),
                "affected": self.mean((self.status == B) | (self.status == X))}


# ==========================================================================
# Assimilation + forecast for one scenario / checkpoint
# ==========================================================================
class Forecaster:
    def __init__(self, ds: Dataset, spread: SpreadModel, sensors: SensorModel | None,
                 n: int = 200, burn_ticks: int = 6, temper: float = 0.3, seed: int = 0):
        self.ds, self.spread, self.sensors = ds, spread, sensors
        self.n, self.D, self.temper, self.seed = n, burn_ticks, temper, seed
        self.ess_log: list = []
        self._kernels: dict = {}

    def kernel_at(self, scenario: str, cutoff: int, step: int) -> np.ndarray:
        key = (scenario, cutoff, step)           # after the cutoff the daily cycle moves the wind
        if key not in self._kernels:
            wf = self._wf(scenario, cutoff)
            ws, wd = wf.wind(step)
            self._kernels[key] = kernel(self.ds, self.spread, ws, wd)
        return self._kernels[key]

    def _wf(self, scenario, cutoff):
        k = ("wf", scenario, cutoff)
        if k not in self._kernels:
            self._kernels[k] = WeatherField(self.ds, scenario, cutoff)
        return self._kernels[k]

    def reconstruct(self, scenario: str, cutoff: int, assimilate: bool = True) -> Ensemble:
        """Run the ensemble from ignition to `cutoff`, using only packets that had arrived."""
        ds = self.ds
        sc = ds.scenarios.set_index("scenario_id").loc[scenario]
        ens = Ensemble(ds, self.n, self.D, seed=self.seed)
        ens.ignite(int(sc.ign_row), int(sc.ign_col))
        obs = None
        if assimilate and self.sensors is not None:
            th = ds.thermal[(ds.thermal.scenario_id == scenario) &
                            (ds.thermal.available_step <= cutoff) & (ds.thermal.event_step <= cutoff)]
            if len(th):
                ll = self.sensors.loglik(th["value"].to_numpy(), th["source_id"].to_numpy()) * self.temper
                obs = th[["event_step", "row", "col"]].assign(l0=ll[:, 0], l1=ll[:, 1], l2=ll[:, 2])
                obs = obs.groupby(["event_step", "row", "col"], as_index=False)[["l0", "l1", "l2"]].sum()
                obs = {k: g for k, g in obs.groupby("event_step")}
        for k in range(int(sc.initial_step), cutoff + 1):
            if obs is not None and k in obs:
                g = obs[k]
                self.ess_log.append(ens.assimilate(g["row"].to_numpy(), g["col"].to_numpy(),
                                                   g[["l0", "l1", "l2"]].to_numpy()))
            if k < cutoff:
                ens.step(self.kernel_at(scenario, cutoff, k))
        return ens

    def forecast(self, scenario: str, cutoff: int, horizons=(3, 6), assimilate: bool = True) -> dict:
        ens = self.reconstruct(scenario, cutoff, assimilate)
        now = ens.probabilities()
        unaffected = (ens.status == U)
        out = {"burning": now["burning"], "affected": now["affected"]}
        fut = ens.copy(seed=self.seed + 1)
        for h in range(1, max(horizons) + 1):
            fut.step(self.kernel_at(scenario, cutoff, cutoff + h - 1))
            if h in horizons:
                out[f"new{h}"] = fut.mean(unaffected & ((fut.status == B) | (fut.status == X)))
        out["ensemble"] = ens
        return out
