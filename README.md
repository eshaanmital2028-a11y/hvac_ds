# Complete Heating, Ventilation, A/C Electricity Model using the Per-Household Heat Pump Adoption and Spatial Energy Modeling Framework

Heating and cooling electricity (which includes heat pumps, resistance, A/C) for the households of any county (and DC) in mainland US. 
Created for 2020 weather and SSP-2 4.5 and SSP-5 8.5 Climate Scenarios (defined 2020 by UTC). This is easy to replace for other years by swapping temperature folder.

## Run this model

Create an SBATCH file and run for any county from hvac_model.py. This requires using UVA Biocomplexity's NSSAC synthetic population, including the time-use data.

    `python hvac_model.py <scenario> <fips> <households> [--pumps 1-10] [--sizing percentile|rot|both][--start 2020-07-01] [--end 2020-07-31] [--timezone America/Denver] [--out DIR]`

The first three values are required, in this order:

| Value | Choices |
|---|---|
| climate scenario | `baseline`, `245`, `585` |
| county FIPS code | state FIPS + county FIPS, e.g. `51059` (Fairfax, VA) or `6051` (Mono, CA) |
| households | `all`, or `ehp` (homes with an electric heat pump) |

Options, this:

| Option | Choices | Default |
|---|---|---|
| `--pumps` | `1` to `10`: heat pumps averaged per home, closest in size first | `1` |
| `--sizing` | `percentile` (design temperature), `rot` (20 Btu/h per sq ft), `both` | `percentile` |
| `--start`, `--end` | days of yr 2020, such as `2020-07-01` | the whole year |
| `--timezone` | the county's time zone, such as `America/Denver` (for states with more than one zone) | the state's main zone |
| `--out` | a folder for the results | `results/...` here |

## Results
`results/<scenario>/county_<fips>_<households>_<n>pumps_state/` 
* `county_hourly.csv`: all the chosen homes added with, one row per day and hour: `heating_kwh`, `cooling_kwh`, `total_kwh`.
* `homes/<date>.parquet`: one row per household: `climate_key`, `date`, `equipment` (1 heat pump, 2 electric
  resistance, 3 natural gas, 4 other), the day's `heating_kwh`, `cooling_kwh`, `total_kwh`, and `heating_h00..h23`,
  `cooling_h00..h23`.


Days are the county's local standard time (no daylight saving for ease of creating 24-hour profiles.) The setpoint hours follow the local clock. The
NLDAS file ends at midnight UTC, so the last hours of 31 December (5 in the East, 8 in the West) are empty. To rectify this, run the model for the next year and swap weather data.

## What the model does


| Home | Heating | Cooling |
|---|---|---|
| heat pump | the heat pump, backup resistance included | the heat pump |
| electric resistance | the whole heating load | heat pump cooling |
| natural gas or other fuel | none | heat pump cooling |

Every home is cooled. This was an assumption made, since the framework was designed for Virginia. This is not accurate for some states (e.g., Washington (State)).
To rectify this, we propose adding a binary A/C adoption classifier.

## The state twins: Adoption, ResStock insulation and then nationwide windows
`process_base_synthetic_population.py` adds adoption to the populations.
`build_twin_resstock.py` climate makes the NLDAS (weather) files. Then, `build_twin_resstock.py --S <state FIPS>` writes one twin per state.

`resstock_insulation.py` builds the tables (`python resstock_insulation.py VA` prints them). The twin has no attic or
wall type, so they are summed out, meaning weighted by how common each is in that region and age:


Packages / Setup:
To rebuild the environment:
`module load miniforge
python3 -m venv ~/hvac-env
source ~/hvac-env/bin/activate
pip install numpy==2.5.4 pandas==3.1.0 polars==2.2.0 pyarrow==26.0.0 tzdata==2026.5 \
            scipy==1.18.1 xarray==2026.9.0 netCDF4==1.7.5.1.post1 xgboost==3.4.1 \
            scikit-learn==1.8.0 joblib==1.6.0 geopandas==1.2.0 shapely==2.2.0 pyproj==3.8.0`



