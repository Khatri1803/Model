# Mission 01: The Fireline

**Ooty Hacks 2026** · Wildfire spread simulation, AI risk prediction and multi-agent firefighter dispatch on a 64×64 grid (100 m cells, 10-minute ticks). Runs fully offline.

## Problem

A wildfire starts on a 6.4 km × 6.4 km landscape. Given terrain, vegetation, moisture, wind and a history of past ignitions, we:

1. clean messy input data,
2. predict which cells are most at risk,
3. simulate how the fire spreads, and
4. dispatch a limited firefighting fleet so less land burns.

We measure success against a naive dispatcher under identical conditions.

## Organiser datasets and The Blackout (bonus mission)

The official datasets (`terrain.csv`, `weather.csv`, `weather_packets.csv`, `thermal_packets.csv`, `resources.csv`, `historical_transitions.csv`, `scenario_catalog.csv`, `checkpoints.csv`, `calibration_truth.csv`) are in `data_ooty/`. `run_mission.py` recognises them and runs the organiser pipeline:

```bash
python run_mission.py --input data_ooty --output results_ooty     # about 2 minutes, offline
streamlit run app.py                                              # opens on "Organiser data + Blackout"
```

Outputs in `results_ooty/`:

| File | Contents |
|---|---|
| `blackout_predictions.csv` | For every scenario, checkpoint and cell: P(burning now), P(affected now), P(newly affected within 30 min), P(newly affected within 60 min). Columns are named like `calibration_truth.csv`. |
| `blackout_dispatch.csv` | For every checkpoint: which cells each unit should treat in the next 60 minutes, in order. |
| `ooty_results.json` | Every metric: data fixes, model validation, sensor reliability, plans, containment comparison. |
| `adaption_upload/historical_transitions_clean.csv` | Cleaned training data, ready to upload to Adaption AI. |

### Method

1. **Cleaning** (`ooty_data.py`). Removes duplicate rows and packets and converts feet to metres and km/h to m/s. Percent readings become fractions. Readings marked −999 or out of range are dropped: sensor fractions of 1.35 or 1.9, percentages above 100, wind of 95 m/s, directions of 400° or 721°, humidity above 100%. Missing fuel or moisture is filled from neighbouring cells. Rock is marked as not burnable, which matches `calibration_truth.burnable` in all 4,096 cells. Every fix is counted in the report. Grid orientation (y increases northwards) was checked against the CAL01 fire, which drifts north while the wind blows from the south. A mirrored grid fits clearly worse (AUC 0.87 against 0.96 at step 54).
2. **Spread model** (`ooty_model.SpreadModel`). Gives P(a burning cell ignites a neighbour within 10 minutes), learned from the 11,700 historical transitions. Three model types were compared with 5-fold cross-validation grouped by historical scenario, and logistic regression won (ROC-AUC 0.833, log loss 0.371 against 0.496 for a constant rate). Its effects match physics: more fuel, wind toward the target and uphill all raise the odds, while moisture and diagonal distance lower them.
3. **Physics simulation.** A cellular automaton driven by that model and by a **time-varying wind map**. The wind map is interpolated from the station packets, so the simulation follows the mid-fire wind shifts. A cell burns for 5 steps. With no sensor input it reproduces the CAL01 fire: 1,292 cells affected at step 42 against 1,211 true, and 2,983 against 2,920 at step 66.
4. **Blackout state reconstruction** (`ooty_model.Forecaster`). A **particle filter** with 200 ensemble members. At every step, each thermal packet measured then, and already *available* by the checkpoint, reweights the members by how well their fire explains it. Each sensor has its own reliability model learned from CAL01. Members keep physically consistent fires, so the filter carries the fire through sensor blackouts and conflicting drones. After the checkpoint, the ensemble runs on 3 and 6 steps to forecast new spread. Probabilities are then calibrated (isotonic) and made logically consistent.
5. **Dispatch** (`ooty_dispatch.py`). Uses the real units from `resources.csv`: speed in metres per minute, a load of 6–14 cells per trip, and a 25–50 minute refill. The *baseline* sends each unit to the nearest burning cell. The *optimized* strategy scores every cell by expected damage avoided: ignition probability × onward spread, or the remaining spread of a burning cell. It discounts that by travel time and assigns units greedily to separate stretches of the fire front. A burning cell is valued like an unburned one: every neighbour it would ignite *plus that neighbour's onward spread*, so putting out flames is not undervalued against cutting firebreaks. Each trip puts out burning cells first, then cuts the break. Every ready unit is replanned each step, and a unit with no cluster of its own still moves toward the fire (staging), so no unit waits at base while a young fire grows.

### Results (from `results_ooty/ooty_results.json`)

Blackout forecasts on CAL01. Each checkpoint was predicted with sensor and calibration models fitted on the *other four* checkpoints, over burnable cells only:

| Target | Average precision, physics only → with sensors | Log loss, physics only → with sensors |
|---|---|---|
| Burning now | 0.331 → **0.401** | 0.189 → **0.164** |
| Affected now | 0.957 → **0.966** | 0.184 → **0.152** |
| Newly affected within 30 min | 0.193 → **0.243** | 0.149 → **0.134** |
| Newly affected within 60 min | 0.351 → **0.453** | 0.212 → **0.192** |

Containment over 20 seeds per scenario, with the same weather, ignition, units and random numbers for both strategies:

| Scenario | Mean burned area | Median burned area | Fires contained | Mean containment time | Unit travel | Cells treated | Seeds better / tied / worse |
|---|---|---|---|---|---|---|---|
| CAL01 | 939.8 → **11.3 ha** (−98.8%) | 366.5 → **9.5 ha** | 10/20 → **20/20** | 400 → **62 min** (−84.5%) | 39.8 → **22.6 km** (−43%) | 124.5 → **17.2** | 17 / 2 / 1 |
| BLIND01 | 722.5 → **11.0 ha** (−98.5%) | 22.0 → **9.5 ha** | 13/20 → **20/20** | 307 → **61.5 min** (−80.0%) | 33.8 → **22.7 km** (−33%) | 88.5 → **17.0** | 17 / 2 / 1 |
| BLIND02 | 840.7 → **10.9 ha** (−98.7%) | 23.0 → **9.5 ha** | 11/20 → **20/20** | 367.5 → **60.5 min** (−83.5%) | 37.4 → **22.5 km** (−40%) | 106.6 → **16.9** | 17 / 1 / 2 |

**How containment time is measured.** It is the time until no cell is burning. A run that is never contained counts as the full 720-minute horizon, so the baseline's failures are not dropped from its mean (the true time is longer still). Over only the seeds where *both* strategies contained the fire, the optimized strategy is still faster: CAL01 80.0 → 62.0 min (10 seeds), BLIND01 84.6 → 60.8 min (13), BLIND02 79.1 → 60.9 min (11).

**Where the optimized strategy loses.** In 4 of the 60 runs the optimized strategy burned more than the baseline, each time by exactly **1 ha**, on fires under 20 ha. The large average gain does not depend on a few outliers: the median burned area also falls in every scenario.

60-minute plans at the Blackout checkpoints are scored on the uncertain (ensemble) fire. The optimized plan always expects fewer new cells than the baseline plan, which in turn expects fewer than doing nothing. Example: BLIND01, step 66: 241 (no action) → 234 (baseline) → 212 cells (optimized). Across all 15 checkpoints, the optimized plan saves 2.9–5.2× as many cells as the baseline plan (cells saved = no action − plan). Absolute gains are bounded because the units start from their bases at the map corners, about an hour from a fire that is already large.

### Adaption AI

The core run stays offline, so Adaption AI is connected through files. Each run writes `adaption_upload/historical_transitions_clean.csv`. Upload it to Adaption, augment or adapt it there, and put the returned CSV (same columns) in `adaption/`. The next run first validates it: ranges, labels, duplicates, and exact copies of real rows. It then cross-validates the spread model with and without the extra rows, always scoring on **real** historical scenarios only, and uses the extra data only if it lowers the real-data log loss. The decision and both scores are written to `ooty_results.json → adaption_ai`.

### Assumptions and limits

- `capacity_cells` is read as cells per trip and `cooldown_min` as the refill time after a load is used up. Treating a cell also costs one cell of the unit's movement that step. Treated unburned cells become firebreaks; treated burning cells are put out.
- At a checkpoint the units are planned from their bases. The containment comparison runs the whole scenario with the fire state known.
- After a checkpoint, each station's last observed wind is carried forward and moved by the daily cycle in `weather.csv`, interpolated between hours (scenario step 0 = hour 0; packet temperatures match the climatology best at that offset, MAE 1.3 °C). On the 1,381 packets measured in the 60-minute windows, this cuts wind-speed error from 1.00 to 0.81 m/s and direction error from 36.1° to 34.8° against plain persistence. Fire forecast scores are unchanged within ±0.003. A sudden wind shift that is not part of the daily cycle still cannot be anticipated.
- Sensor models and calibration are learned from the single labelled scenario, CAL01. The blind scenarios come from the same generator, but the scores above are measured on CAL01 only.
- Humidity and temperature are cleaned and used to align scenario time with the climatology, but they do not enter the spread model, because the historical transitions have no such columns, so their effect cannot be learned from the data supplied. Fuel moisture, which is in the transitions, carries the drying effect.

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

Drop the dataset's CSV files onto the upload box in the sidebar (all files together), or type a folder path in the box below it. With no upload it loads `data/`. Uploaded files stay on this machine.

**TFRecord files** (Kaggle's *Next Day Wildfire Spread*) work directly, without TensorFlow. Click "Browse for a .tfrecord file" in the sidebar, or type its path, then choose a fire. These files are read from disk because they are too big to upload. On the command line:

```
python run_mission.py --input path/to/file.tfrecord --output results_ndws --sample 322
```

Without `--sample` it uses the largest clean fire, and ignition starts inside that fire unless `--ignition` is given. The dataset's cells are 1 km and its masks one day apart, while the simulator uses 100 m cells and 10-minute ticks, so hectares and minutes are simulated values. `convert_tfrecord.py` documents how each layer is mapped.

1. **Live Simulation & Controls.** An animated grid (Play button or tick scrubber) shows Unburned, Burning, Burned and Contained cells. Wet, unburnable ground is shown separately. The Random Forest risk heatmap is overlaid, and units appear with dashed lines to their targets. Sidebar sliders set wind speed, wind direction, fleet size, ignition cell, seed and horizon.
   **Priority cell inspector:** click any cell on the map (or a Top 10 button, or type a row and column) to see why it is a priority. The panel shows its rank, score, chance of igniting in the next tick and AI risk. It also breaks the spread probability into slope, wind, fuel and moisture effects, using the simulator's own formulas, with a plain-English summary. The score is the optimizer's own target value before travel time. Temperature and humidity are shown if the dataset has them, as context only. Clicking uses Streamlit's bundled Altair charts, so it needs no extra package.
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
| Burned area | 4,058 ha | 61 ha | −98.5% (3,997 ha saved) |
| Containment time | 1,000 min | 220 min | −78% |
| Unit travel | 34.4 km | 23.2 km | −32% |
| Suppression actions | 150 | 30 | −80% |

Over seeds 0–19, the optimized strategy was better in 19 runs, tied in 1 and worse in none (mean burned area 3,463 → 264 ha, −92%).

## Assumptions

- Grid rows are y (row 0 = north) and columns are x (column 0 = west). One cell is 100 m × 100 m (1 ha) and one tick is 10 min.
- Wind direction is meteorological: degrees the wind blows **from**.
- Terrain and weather are static during a run.
- Expected valid ranges: elevation 0–500 m, vegetation density 0–1, moisture 0–1, wind speed ≥ 0. Values outside these ranges are clipped and counted.
- If a required field is missing from a dataset, it is filled with a neutral constant and a warning is recorded in the summary.
- Units start evenly spaced on a ring around the grid centre, all with the same capabilities.

## Limitations

- **Spread coefficients are not calibrated** to any real fire. They give plausible relative behaviour (wind and slope effects), not real-world rates. Maximum spread is 1 cell per tick (0.6 km/h).
- **The risk model is only as good as its labels.** On the sample data (391 burned cells out of 4,096), hold-out ROC-AUC is 0.69 and accuracy equals the majority-class baseline (0.904), so the model ranks cells somewhat better than chance but is not a reliable classifier. For that reason the optimizer uses the risk map only as a light tie-breaker (weight 0.3) and relies mainly on the simulator's physics. The dashboard says this explicitly.
- Dispatch is greedy, one tick at a time, not a globally optimal plan. Units ignore terrain when moving and have unlimited water within their action budget.
- In some weather settings (for example a very strong wind toward wet ground), fires burn out on their own. The optimizer's advantage then disappears and can turn slightly negative. Use the multi-seed check rather than trusting a single seed.
- Accuracy, ROC-AUC and the feature ranking come from a single hold-out split.
