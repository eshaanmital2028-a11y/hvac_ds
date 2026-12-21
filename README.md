# Complete HVAC Electricity Model

Heating and cooling electricity for Virginia households, hourly, for 2020 weather or a climate scenario (ssp245 and 585). disclaimer: the full completed model will be available in dataverse soon. this is the unfinished version. here is the preliminary readme for the full one.

## to run it

```bash
cd /Complete_Updated_HVAC_Electricity_Model
sbatch run_hvac.sbatch 585 51059 ehp
sbatch run_hvac.sbatch baseline 51059 all --pumps 10 --sizing both
```

| Value | Choices |
|---|---|
| climate scenario | `baseline`, `245`, `585` |
| county FIPS code | a Virginia county or city, `51...` |
| households | `all`, or `ehp` (homes with an electric heat pump) |

Options, after these reqrured values:

| Option | Choices | Default |
|---|---|---|
| `--pumps` | `1` to `10`: heat pumps averaged per home, closest in size first | `1` |
| `--sizing` | `percentile` (design temperature), `rot` (20 Btu/h per sq ft), `both` | `percentile` |
| `--start`, `--end` | days of 2020, such as `2020-07-01` | the whole year |
| `--out` | a folder for the results | `results/...` here |
| `--twin` | `original` (the loop scripts' twin) or `resstock` (ResStock insulation, see below) | `original` |



## Results

Results:
`results/<scenario>/county_<fips>_<households>_<n>pumps/` 

* `county_hourly.csv`: all chosen homes added up, one row per day and hour: `heating_kwh`, `cooling_kwh`, `total_kwh`.
* `homes/<date>.parquet`: one row per household: `climate_key`, `date`, `equipment` (1 heat pump, 2 electric
  resistance, 3 natural gas, 4 other), the day's `heating_kwh`, `cooling_kwh`, `total_kwh`, and `heating_h00..h23`,
  `cooling_h00..h23`.


Days and hours are Eastern Standard Time (EST) so as not to have two hrs with different values on one day and have consistent 24-hr load profiles.

| Home | Heating | Cooling |
|---|---|---|
| heat pump | the heat pump, backup resistance included | the heat pump |
| electric resistance | the whole heating load | heat pump cooling |
| natural gas or other fuel | none | heat pump cooling |

Every house is cooled in this model because virginia has a high adoption rate.

How it differs from the older script:

* **Which homes have a heat pump** comes from `Adoption/best_random_forest_virginia.joblib`. `adoption.py` applies it
  giving each home the random number it had in `ten_seed_model_RF.ipynb`, and writes `heat_pump_homes_va.parquet` here. Run
  `sbatch adoption.sbatch` once before the first run.
* **One heat pump by default;** `--pumps 10` averages ten.

Everything else about a home comes from `digital_twin_reference_FULL.parquet`

## ResStock insulation (`--twin resstock`)

`sbatch build_twin.sbatch` writes `EnergyModeling_InputFiles/digital_twin_reference_FULL_resstock.parquet` (log
`build_twin_JOBID.log`). 
