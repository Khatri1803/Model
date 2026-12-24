# Mission 01: The Fireline

**Ooty Hacks 2026** · Wildfire spread simulation, AI risk prediction and multi-agent firefighter dispatch on a 64×64 grid (100 m cells, 10-minute ticks). Runs fully offline.

## Problem

A wildfire starts on a 6.4 km × 6.4 km landscape. Given terrain, vegetation, moisture, wind and a history of past ignitions, we:

1. clean messy input data,
2. predict which cells are most at risk,
3. simulate how the fire spreads, and
4. dispatch a limited firefighting fleet so less land burns.

We measure success against a naive dispatcher under identical conditions.

## Architecture

```
 data/*.csv ──► data_pipeline.py ──► clean 64×64 arrays + data_quality_summary
                                         │
                                         ├──► predictor.py ──► risk_map (Random Forest) + validation metrics
                                         │                        │
                                         ▼                        ▼
                                    simulator.py  ◄──────  optimizer.py
                              (cellular automata)     (baseline vs optimized dispatch,
                                                       same seed / ignition / fleet)
                                         │
              run_mission.py  ───────────┴──► results/results.json   (Round 1, automated)
              app.py          ───────────────► Streamlit dashboard   (Round 2, judges)
```

| File | Role |
|---|---|
| `data_pipeline.py` | Loads **every** `*.csv` in the input folder and classifies each by its columns, not its filename. A file with `x, y, burned` is ignition history; a file with `x, y` plus other columns is a grid layer. It removes duplicates, drops bad or out-of-grid coordinates, clips out-of-range values (wraps wind angles), and fills gaps with a spatial neighbour mean (circular mean for angles). It tolerates `;`/tab delimiters, BOMs, Latin-1, `row`/`col` headers, `yes`/`no` labels and `inf`/`N/A` values. Returns arrays plus a `data_quality_summary`. |
| `predictor.py` | Builds 7 features per cell (elevation, slope, vegetation, moisture, wind speed, sin/cos wind direction) and trains a Random Forest on historical burn labels. It reports hold-out accuracy, the majority-class baseline, ROC-AUC and feature importances, and outputs a `risk_map`. If the labels are too sparse to train on, it falls back to a dryness heuristic instead of crashing. |
| `simulator.py` | Probabilistic cellular-automata fire spread (states: Unburned, Burning, Burned, Contained). Read-only `threat_maps()` exposes live ignition probabilities and spread potential without touching the RNG. |
| `optimizer.py` | Fleet model plus two dispatch policies run in the same engine: **baseline** (nearest burning cell) and **optimized** (risk-aware, coordinated). Also handles comparison, multi-seed robustness and the improvement maths. |
| `run_mission.py` | Round 1 command-line entry point. Runs the whole pipeline and writes `results.json`. |
| `app.py` | Round 2 Streamlit dashboard with 3 tabs. |
| `data/mock_data.py` | Generates the sample dataset (with deliberate NaNs and duplicates). |

## How to run (offline)

```bash
pip install -r requirements.txt          # numpy, pandas, scikit-learn, matplotlib, streamlit
```

### Round 1: automated evaluator

```bash
python run_mission.py --input data --output results
```

- Defaults: `--input data`, `--output results`, `--seed 42`, ignition `(32, 32)`, `--max-ticks 120` (20 h), `--units 6`.
- Optional flags: `--ignition ROW COL`, `--grid-size N`, `--robustness-seeds N` (0 skips the check).
- Logs `[1/4] … [4/4]` with `PASSED`/`FAILED` per stage and a final `STATUS:` line.
- Exit code `0` means every stage passed and `1` means one failed. `results.json` is written either way, with an `errors` list.
- Each stage is isolated. If the predictor fails, the optimizer still runs without a risk map. If the requested ignition cell is too wet to burn, the nearest ignitable cell is used and the switch is logged.

`results/results.json` contains these top-level keys:

| Key | Contents |
|---|---|
| `status`, `stages`, `errors`, `config`, `runtime_seconds` | Run bookkeeping |
| `data_quality_summary` | Missing values fixed, duplicates removed, invalid rows dropped, values clipped (each with a per-field or per-file breakdown), plus files loaded/skipped and warnings |
| `predictor_metrics` | Accuracy, majority-class baseline accuracy, ROC-AUC, feature importances, top 5 risk coordinates, target and positive rate |
| `baseline_metrics`, `optimized_metrics` | `total_burned_cells`, `total_burned_hectares`, `containment_time_minutes`, `active_burning_cells`, `ticks_elapsed`, `total_unit_travel_distance_km`, `total_resources_used` |
| `improvement_pct` | Burned-area, containment-time, distance and resource reductions in %, plus absolute deltas: hectares saved, minutes saved, km delta, actions delta |
| `robustness` | The same comparison repeated over 20 seeds |

### Round 2: dashboard

```bash
streamlit run app.py
```

1. **Live Simulation & Controls.** An animated grid (Play button or tick scrubber) shows Unburned, Burning, Burned and Contained cells. Wet, unburnable ground is shown separately. The Random Forest risk heatmap is overlaid, and units appear with dashed lines to their targets. Sidebar sliders set wind speed, wind direction, fleet size, ignition cell, seed and horizon.
2. **Baseline vs Optimized.** KPI cards for hectares saved, containment time, travel distance and resources used. Bar charts and final burn footprints are shown side by side under the same seed, and a button runs the multi-seed robustness check.
3. **Data Quality & Model Validation.** The data quality table, feature importances, accuracy vs majority baseline vs ROC-AUC, the top risk cells, and an explanation of the imbalanced-data metrics.

At the default slider values, the dashboard reproduces `results.json` exactly.

## Methodology

### Fire spread (cellular automata)

Each tick, every burning cell tries to ignite each of its 8 unburned neighbours with probability

```
p = p_base · fuel · moisture_factor · wind_factor · slope_factor        (clipped to [0, 1])

fuel            = vegetation_density (target cell)
moisture_factor = 1 − moisture / 0.8          (cells with moisture ≥ 0.8 never burn)
wind_factor     = exp(0.045·V) · exp(0.131·V·(cos θ − 1))
                  V = wind speed (m/s), θ = angle between spread direction and downwind direction
slope_factor    = exp(0.078 · slope°)         (uphill spread is faster)
```

These are the functional forms of Alexandridis et al. (2008). A cell burns for 2–5 ticks (denser fuel burns longer), spreading on every tick, then becomes Burned. Independent neighbour attempts are combined as `1 − Π(1 − pᵢ)`. Spread probabilities are precomputed once, because terrain and weather are static.

### Risk prediction (Random Forest)

The model is `RandomForestClassifier(n_estimators=100, min_samples_leaf=5)`, trained on one sample per cell. The label is "this cell burned historically". If there are too few burned cells, it switches to "had an ignition". It is validated on a stratified 25% hold-out, then refit on all cells to produce `risk_map`.

We report accuracy **next to the majority-class baseline and ROC-AUC**. Only about 1% of cells are positive, so a model that always predicts "no fire" already gets about 99% accuracy. ROC-AUC measures whether risky cells are *ranked* above safe ones, and ranking is what the dispatcher actually uses.

### Multi-agent dispatch

Unit rules are identical for both strategies:

- speed: 3 cells (300 m) per tick, with 8-directional moves
- action range: 1 cell
- 25 suppression actions per unit, with a 1-tick cooldown after each action
- a suppressed unburned cell becomes a firebreak; a suppressed burning cell is put out

| Strategy | Policy |
|---|---|
| Baseline | Each unit goes to the nearest burning cell. There is no coordination, so units pile onto the same cell. |
| Optimized | Each tick, every burning cell and every threatened unburned cell is scored by the **expected number of cells it would still burn**. The score comes from the simulator's live `threat_maps()`: `P(ignite) × (1 + spread_potential × burn_ticks)`. It is scaled by `1 + 0.3 × normalised risk_map` and discounted by the unit's travel time. Units are then assigned greedily to distinct targets, with a penalty for crowding the same stretch of front. |

**Fair comparison.** Both strategies use the same seed, ignition and fleet start positions. The simulator draws one random field per tick, so both runs see the same "luck" (common random numbers). Any difference in outcome comes from the dispatch policy alone.

**Sample results** (`data/`, seed 42, ignition (32, 32), 6 units):

| | Baseline | Optimized | Change |
|---|---|---|---|
| Burned area | 183 ha | 62 ha | −66% (121 ha saved) |
| Containment time | 550 min | 190 min | −65% |
| Unit travel | 36.1 km | 23.8 km | −34% |
| Suppression actions | 89 | 28 | −69% |

Over seeds 0–19, the optimized strategy was better in 17 runs, tied in 2 and worse in 1 (mean burned area −74%). Without any suppression, the same fire burns 662 ha and is still active after 20 h.

## Assumptions

- Grid rows are y (row 0 = north) and columns are x (column 0 = west). One cell is 100 m × 100 m (1 ha) and one tick is 10 min.
- Wind direction is meteorological: degrees the wind blows **from**.
- Terrain and weather are static during a run.
- Expected valid ranges: elevation 0–500 m, vegetation density 0–1, moisture 0–1, wind speed ≥ 0. Values outside these ranges are clipped and counted.
- If a required field is missing from a dataset, it is filled with a neutral constant and a warning is recorded in the summary.
- Units start evenly spaced on a ring around the grid centre, all with the same capabilities.

## Limitations

- **Spread coefficients are not calibrated** to any real fire. They give plausible relative behaviour (wind and slope effects), not real-world rates. Maximum spread is 1 cell per tick (0.6 km/h).
- **The risk model is only as good as its labels.** On the sample data (50 burned cells out of 4,096), hold-out ROC-AUC is about 0.41, which is no better than chance. For that reason the optimizer uses the risk map only as a light tie-breaker (weight 0.3) and relies mainly on the simulator's physics. The dashboard says this explicitly.
- Dispatch is greedy, one tick at a time, not a globally optimal plan. Units ignore terrain when moving and have unlimited water within their action budget.
- In some weather settings (for example a very strong wind toward wet ground), fires burn out on their own. The optimizer's advantage then disappears and can turn slightly negative. Use the multi-seed check rather than trusting a single seed.
- Accuracy, ROC-AUC and the feature ranking come from a single hold-out split.
