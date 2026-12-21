# Complete Updated HVAC Electricity Model

Heating and cooling electricity for Virginia households, hour by hour, for 2020 weather or a climate scenario.

## Run it

```bash
cd /project/bii_nssac/EnergyModelling/HeatPump/Complete_Updated_HVAC_Electricity_Model
sbatch run_hvac.sbatch 585 51059 ehp
sbatch run_hvac.sbatch baseline 51059 all --pumps 10 --sizing both
```

The first three values are required, in this order:

| Value | Choices |
|---|---|
| climate scenario | `baseline`, `245`, `585` |
| county FIPS code | a Virginia county or city, `51...` |
| households | `all`, or `ehp` (homes with an electric heat pump) |

Options, after them:

| Option | Choices | Default |
|---|---|---|
| `--pumps` | `1` to `10`: heat pumps averaged per home, closest in size first | `1` |
| `--sizing` | `percentile` (design temperature), `rot` (20 Btu/h per sq ft), `both` | `percentile` |
| `--start`, `--end` | days of 2020, such as `2020-07-01` | the whole year |
| `--out` | a folder for the results | `results/...` here |
| `--twin` | `original` (the loop scripts' twin) or `resstock` (ResStock insulation, see below) | `original` |

Messages go to `hvac_JOBID.log` in the folder you submit from. `squeue -u $USER` shows whether the job is waiting or
running. The job uses the Python environment in `~/xgb-env`.

The job asks for 10 hours. A year for the largest county (Fairfax, 392,000 homes) with ten pumps and both sizings is
the slowest case and has not been timed.

## Results

`results/<scenario>/county_<fips>_<households>_<n>pumps/` (a part-year run adds the dates to the name), with one
folder for each sizing method, `percentile/` and `rot/`, holding:

* `county_hourly.csv`: all chosen homes added up, one row per day and hour: `heating_kwh`, `cooling_kwh`, `total_kwh`.
* `homes/<date>.parquet`: one row per household: `climate_key`, `date`, `equipment` (1 heat pump, 2 electric
  resistance, 3 natural gas, 4 other), the day's `heating_kwh`, `cooling_kwh`, `total_kwh`, and `heating_h00..h23`,
  `cooling_h00..h23`.

```python
import pandas as pd
t = pd.read_parquet("results/ssp585/county_51059_ehp_1pumps/percentile/homes")   # large counties need much memory
```

Days and hours are Eastern Standard Time, as in the `heatpump_loop` scripts (no daylight saving). 31 December has
hours 00-18 only, because the weather files end there; hours 19-23 are empty.

## What the model does

It is the calculation of `Code/Energy_Modeling/heatpump_loop_steps1.py` (baseline), `steps2.py` (SSP245) and
`steps3.py` (SSP585), which are unchanged. The scenarios differ only in the temperature column read from
`Output_HP/temp_output_climate_scenarios_FULL`: `Tair`, `Tair_SSP245` or `Tair_SSP585`. Homes, equipment and pump
sizes are the same in all three.

| Home | Heating | Cooling |
|---|---|---|
| heat pump | the heat pump, backup resistance included | the heat pump |
| electric resistance | the whole heating load | heat pump cooling |
| natural gas or other fuel | none | heat pump cooling |

Every house is cooled

How it differs from the older script:

* **Current equipment only** (`HVAC_Equipment_Scenario_1`). No adoption scenarios 2 and 3.
* **Which homes have a heat pump** comes from `Adoption/best_random_forest_virginia.joblib`. `adoption.py` applies it
  giving each home the random number it had in `ten_seed_model_RF.ipynb`, and writes `heat_pump_homes_va.parquet` here. Run
  `sbatch adoption.sbatch` once before the first run, and again if the forest file changes; it also runs the check.
* **One heat pump by default;** `--pumps 10` averages ten, as the loop scripts do.

Everything else about a home comes from `digital_twin_reference_FULL.parquet`, the loop scripts' own twin, so the
random draws (thermostats, insulation, windows, pump picks for both sizings, sleep and wake times) are the same as
theirs. With `--pumps 10`, a home whose equipment the Virginia forest did not change gives the loop scripts' numbers.

## ResStock insulation (`--twin resstock`)

`sbatch build_twin.sbatch` writes `EnergyModeling_InputFiles/digital_twin_reference_FULL_resstock.parquet` (log
`build_twin_JOBID.log`). It is `heatpump_preprocessing_steps.py` copied as `build_twin_resstock.py` with one change: wall
and roof insulation are drawn from the ResStock files in `EnergyModeling_InputFiles/Insulation/Insulation`, by the
home's ResStock region (Virginia: CR08) and age (`YEARMADERANGE`). The original twin and script are not changed.

`resstock_insulation.py` builds the tables (`python resstock_insulation.py VA` prints them). The twin has no attic or
wall type, so they are summed out, weighted by how common each is in that region and age:

* **Roof/ceiling:** homes with a vented or unvented attic have their insulation on the attic floor (ceiling file);
  homes with a finished attic, cathedral ceiling or no attic have it in the roof (roof file). Each attic type gives one
  distribution of R-values for the top of the house; together they make one row per region and age.
* **Walls:** wood, steel, brick and concrete rows combined the same way; R-value = insulation level.

Uninsulated counts as R-2 (roof) and R-3 (walls), as before. Every other draw is made as in the original, so
thermostats and windows are the same; heat loss and the pump picks change. The build log compares the two twins.

## Check

`sbatch check.sbatch` compares this model with the saved loop-script results for all three scenarios and both sizing
methods, and checks that `ehp` homes get the same numbers as in an `all` run. Its log is `check_JOBID.log`.
