"""Heating and cooling electricity for the homes of one Virginia county.

    python hvac_model.py <scenario> <fips> <households> [--pumps 1-10] [--sizing percentile|rot|both]
                         [--start 2020-07-01] [--end 2020-07-31] [--out DIR] [--twin original|resstock]

    scenario     baseline, 245 or 585
    fips         Virginia county code, e.g. 51059
    households   all, or ehp (heat pump homes only)
    --pumps      heat pumps averaged per home, closest in size first (default 1)
    --sizing     percentile (design temperature, default), rot (20 Btu/h per sq ft) or both

Normally submitted with run_hvac.sbatch. that takes the same arguments.

This is the model of Code/Energy_Modeling/heatpump_loop_steps1.py (baseline), steps2.py (SSP245) and steps3.py
(SSP585), for HVAC_Equipment_Scenario_1 (current equipment), computed for a whole county at once. I basically
just make it easy bcs previously it was a mess and only i could read it.

-Equipment: 1 heat pump, 2 electric resistance, 3 natural gas, 4 other (like propane, heating oil, etc).
-Load = HEAT_LOSS_TERM * |setpoint - outdoor temperature|. This is amount of heat needs to be moved or generated.
 The setpoint depends on the clock hour: asleep, home gone
 (twin occupancy t0..t23 > 0) or away, with the AC set used April to September.
-Heating: heat pump homes use the heat pump (all homes have backup resistance included); while resistance homes use the whole load;
  gas and other homes use no electricity for heating.
-Cooling: every home, as heat pump cooling which is mechanically the same thing as AC..

Homes come from the loop scripts' own digital twin, so every random draw (thermostats, insulation, windows, heat
pump picks, sleep and wake times) is theirs. Only which homes have a heat pump comes from the Virginia random forest
(adoption.py).

Power is in W over one hour, so also Wh. Days and hours are Eastern Standard Time, as in the loop scripts.
"""
import argparse
import datetime
import functools
import os
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = "/project/bii_nssac/EnergyModelling/HeatPump"
HERE = os.path.dirname(os.path.abspath(__file__))
# The digital twin of the loop scripts, written by heatpump_preprocessing_steps.py
TWIN = ROOT + "/EnergyModeling_InputFiles/digital_twin_reference_FULL.parquet"
# The same twin with ResStock insulation by region and home age, written by build_twin_resstock.py (--twin resstock)
RESSTOCK_TWIN = ROOT + "/EnergyModeling_InputFiles/digital_twin_reference_FULL_resstock.parquet"
TWINS = {"original": TWIN, "resstock": RESSTOCK_TWIN}
# Heat pump homes from Adoption/best_random_forest_virginia.joblib, written by adoption.py
HEAT_PUMP_HOMES = HERE + "/heat_pump_homes_va.parquet"
FUEL_TO_EQUIPMENT = {5: 2, 1: 3, 2: 4, 3: 4, 7: 4, 99: 4, -2: 4}     # as in heatpump_preprocessing_steps.py
CATALOG = ROOT + "/EnergyModeling_InputFiles/ENERGY_STAR_Certified_Air-Source_Heat_Pumps_20260824.csv"
# County weather files. Each holds the 2020 temperature and the two climate scenario temperatures, in °C.
TEMPS_DIR = ROOT + "/Output_HP/temp_output_climate_scenarios_FULL"

SCENARIOS = {"baseline": "Tair", "ssp245": "Tair_SSP245", "ssp585": "Tair_SSP585"}
ALIASES = {"245": "ssp245", "585": "ssp585"}
HOUSEHOLDS = ("all", "ehp")
SIZINGS = {"percentile": "percentile", "rot": "ROT"}       # sizing is at the  ending of the twin's pump columns
TIMEZONE = "America/New_York"
BTU_HOUR_TO_WATTS = 0.293071070172222
HEAT_PUMP, ELECTRIC_RESISTANCE, NATURAL_GAS, OTHER_FUEL = 1, 2, 3, 4
SPEC_COLUMNS = ["Heating Capacity at 47°F (Btu/h)", "Heating Capacity at 17°F (Btu/h)",
                "Heating Capacity at 5°F (Btu/h)", "Cooling Capacity (Btu/h)", "COP at 5°F"]
SETPOINT_COLUMNS = ["TEMPHOME", "TEMPGONE", "TEMPNITE", "TEMPHOMEAC", "TEMPGONEAC", "TEMPNITEAC"]


# ---------------------------------------------------------------- inputs
def load_homes(fips, n_pumps=1, sizings=("percentile",), adoption=HEAT_PUMP_HOMES, twin=TWIN):
    """One county's households in file order (the sleep and wake draws depend on that order).

    adoption: the file saying which homes have a heat pump; None keeps the twin's own equipment.
    twin: the digital twin file (default the loop scripts' own; RESSTOCK_TWIN has ResStock insulation).
    """
    columns = (["climate_key", "fips", "HEAT_LOSS_TERM", "HVAC_Equipment_Scenario_1", "FUELHEAT"]
               + [f"t{h}" for h in range(24)] + SETPOINT_COLUMNS
               + [f"heatpump_{i}_by_{SIZINGS[s]}" for s in sizings for i in range(n_pumps)])
    homes = pd.read_parquet(twin, columns=columns, filters=[("fips", "==", fips)])
    if not len(homes):
        raise ValueError(f"no households for county {fips} in {twin}")
    homes = homes.reset_index(drop=True)
    if adoption:
        if not os.path.exists(adoption):
            raise FileNotFoundError(f"{adoption} is missing; make it with: sbatch adoption.sbatch")
        found = pd.read_parquet(adoption, columns=["hid", "heatpump"]).set_index("hid")["heatpump"]
        found = found.reindex(homes["climate_key"])
        if found.isna().any():
            raise ValueError(f"{int(found.isna().sum())} homes of county {fips} are not in {adoption}")
        by_fuel = homes["FUELHEAT"].map(FUEL_TO_EQUIPMENT).to_numpy(float)
        equipment = np.where(found.to_numpy() == 1, HEAT_PUMP, by_fuel)
        homes["HVAC_Equipment_Scenario_1"] = equipment.astype(homes["HVAC_Equipment_Scenario_1"].dtype)
    homes["county_row"] = np.arange(len(homes))
    homes["county_size"] = len(homes)
    return homes


def load_heat_pumps(path=CATALOG):
    """ENERGY STAR ratings by unit ID, cleaned as heatpump_loop_steps1.py does."""
    df = pd.read_csv(path, usecols=["ENERGY STAR Unique ID"] + SPEC_COLUMNS)
    for c in SPEC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("string").str.replace(",", "", regex=False)
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df = df.dropna(subset=SPEC_COLUMNS).drop_duplicates("ENERGY STAR Unique ID")
    return df.set_index("ENERGY STAR Unique ID")


@functools.lru_cache(maxsize=3)
def weather_file(path, column):
    w = pd.read_parquet(path, columns=["climate_key", "time_local", column])
    w["time_utc"] = w.pop("time_local").dt.tz_convert("UTC")
    return w


def load_temps_f(fips, date, climate_keys, scenario, temps_dir=TEMPS_DIR):
    """Outdoor degree F of one EST day: (temperatures shaped (households, hours), the UTC hours they are for).

    The last day of 2020 has only 19 hours in the weather files.
    """
    column = SCENARIOS[scenario]
    times = pd.date_range(f"{date} 05:00", periods=24, freq="h", tz="UTC")
    keys = pd.Index(climate_keys)
    table = None
    for day in (date, date + datetime.timedelta(days=1)):          # files are split by local date
        path = os.path.join(temps_dir, f"county_{fips}", f"temps_month{day.month}day{day.day}.parquet")
        if not os.path.exists(path):
            continue
        w = weather_file(path, column)
        values = w[column].to_numpy()
        if table is None:
            table = np.full((len(keys), 24), np.nan, dtype=values.dtype)
        row = keys.get_indexer(w["climate_key"])
        hour = times.get_indexer(w["time_utc"])
        use = (row >= 0) & (hour >= 0)
        table[row[use], hour[use]] = values[use]
    if table is None:
        raise FileNotFoundError(f"no weather for county {fips} on {date} in {temps_dir}")
    present = ~np.isnan(table).all(axis=0)
    table, times = table[:, present], times[present]
    if table.size == 0 or np.isnan(table).any():
        raise ValueError(f"weather is incomplete for county {fips} on {date}")
    number = table.dtype.type                                      # same precision as the loop scripts
    return (table * number(1.8) + number(32)).astype(float), times


# ---------------------------------------------------------------- the model
def find_capacity_for_temp_vec(value_47, value_17, value_5, value_95, temp):
    value = np.where(
        temp >= 47,
        ((value_95 - value_47) / (95 - 47)) * (temp - 47) + value_47,
        np.where(
            temp >= 17,
            ((value_17 - value_47) / (-30)) * (temp - 17) + value_17,
            ((value_5 - value_17) / (-12)) * (temp - 5) + value_5,
        ),
    )
    value = np.clip(value, 0.0, None)
    return np.where(pd.isna(temp), np.nan, value)


def find_cop_vec(value_5, value_5_cop, capacity_at_temp):
    with np.errstate(divide="ignore", invalid="ignore"):
        max_input = value_5 / value_5_cop
        result = capacity_at_temp / max_input
    invalid = pd.isna(value_5_cop) | (value_5_cop == 0) | (max_input == 0)
    return np.where(invalid, np.nan, result)


def draw_sleep_wake(n, date, fips):
    """find_sleep_wake_time() with the loop scripts' county-and-date seed: one value per household."""
    rs = np.random.RandomState(fips * 10000 + date.month * 100 + date.day)
    if date.weekday() <= 4:
        sleep = rs.normal(23, 1.5, size=n)
    else:
        sleep = rs.normal(23.99, 2, size=n)
    sleep = np.round(sleep.clip(20, 27)) % 24
    wake = np.round(rs.normal(8, 1.5, size=n).clip(4, 11))
    return sleep, wake


def pump_results(load, temps_f, cooling, heating, specs):
    """Heating and cooling input of the pumps in specs (households, pumps, 5), averaged over the pumps."""
    totals = np.zeros((2,) + load.shape)
    counts = np.zeros((2,) + load.shape)
    for i in range(specs.shape[1]):
        c47, c17, c5, c95, cop5 = (specs[:, i, k][:, None] for k in range(5))
        capacity = find_capacity_for_temp_vec(c47, c17, c5, c95, temps_f)
        cop = find_cop_vec(c5, cop5, capacity)
        capacity_w = capacity * BTU_HOUR_TO_WATTS
        resistance = np.clip(load - capacity_w, 0.0, None)
        resistance[cooling & (capacity_w < load)] = 0.0         # no backup resistance while cooling
        delivered = np.where(cooling, np.minimum(load, capacity_w), load - resistance)
        with np.errstate(divide="ignore", invalid="ignore"):
            total = resistance + np.where(cop == 0, 0.0, delivered / cop)
        for k, value in enumerate((np.where(heating, total, 0.0), np.where(cooling, total, 0.0))):
            ok = ~np.isnan(value)
            totals[k] += np.where(ok, value, 0.0)
            counts[k] += ok
    with np.errstate(invalid="ignore"):
        return totals / counts                                  # an unknown pump gives NaN


def hvac_day(homes, temps_f, times, date, fips, pumps, n_pumps=1, sizing="percentile", chunk=20000):
    """One EST day. homes: rows of load_homes (all or any subset). Returns heating_w and cooling_w, each
    (households, hours)."""
    n, hours = len(homes), len(times)
    local_hours = times.tz_convert(TIMEZONE).hour
    rows = homes["county_row"].to_numpy()
    sleep, wake = draw_sleep_wake(int(homes["county_size"].iloc[0]), date, fips)
    sleep, wake = sleep[rows], wake[rows]                       # the whole county's draws, then these homes
    suffix = "AC" if date.month in (4, 5, 6, 7, 8, 9) else ""

    equipment = homes["HVAC_Equipment_Scenario_1"].to_numpy(dtype=float)
    valid = np.isnan(equipment) | np.isin(equipment, [1, 2, 3, 4])
    if not valid.all():
        raise ValueError(f"unexpected equipment codes: {np.unique(equipment[~valid])[:10]}")

    occupancy = homes[[f"t{h}" for h in range(24)]].to_numpy(dtype=float)
    night = homes["TEMPNITE" + suffix].to_numpy(dtype=float)
    home = homes["TEMPHOME" + suffix].to_numpy(dtype=float)
    gone = homes["TEMPGONE" + suffix].to_numpy(dtype=float)
    ua = homes["HEAT_LOSS_TERM"].to_numpy(dtype=float)
    table = np.vstack([pumps[SPEC_COLUMNS].to_numpy(dtype=float), np.full((1, 5), np.nan)])
    specs = table[np.stack([pumps.index.get_indexer(homes[f"heatpump_{i}_by_{SIZINGS[sizing]}"])
                            for i in range(n_pumps)], axis=1)]          # index -1 picks the NaN row

    heating_w, cooling_w = np.empty((n, hours)), np.empty((n, hours))
    for start in range(0, n, chunk):
        part = slice(start, start + chunk)
        s, w = sleep[part], wake[part]
        setpoint = np.empty((len(s), hours))
        for j, hour in enumerate(local_hours):
            is_night = np.where(s > w, (hour >= s) | (hour < w), (hour >= s) & (hour < w))
            setpoint[:, j] = np.where(is_night, night[part],
                                      np.where(occupancy[part, hour] > 0, home[part], gone[part]))
        temps = temps_f[part]
        load = ua[part][:, None] * BTU_HOUR_TO_WATTS * np.abs(setpoint - temps)
        pump_heating, pump_cooling = pump_results(load, temps, setpoint < temps, setpoint > temps, specs[part])
        code = equipment[part][:, None]
        heating_w[part] = np.select(
            [code == HEAT_PUMP, code == ELECTRIC_RESISTANCE, (code == NATURAL_GAS) | (code == OTHER_FUEL)],
            [pump_heating, np.where(pump_heating > 0, load, 0.0), 0.0],
            default=np.nan)                                     # missing equipment code stays missing
        cooling_w[part] = pump_cooling                          # every home
    return heating_w, cooling_w


# ---------------------------------------------------------------- one county, multiple days
def day_table(homes, date, heating, cooling):
    """One row per household: daily kWh, then kWh in each EST hour (empty for hours without weather)."""
    columns = {"climate_key": homes["climate_key"].to_numpy(),
               "date": pa.array([date] * len(homes), pa.date32()),
               "equipment": homes["HVAC_Equipment_Scenario_1"].to_numpy(),
               "heating_kwh": heating.sum(axis=1).astype(np.float32),
               "cooling_kwh": cooling.sum(axis=1).astype(np.float32),
               "total_kwh": (heating + cooling).sum(axis=1).astype(np.float32)}
    for name, values in (("heating", heating), ("cooling", cooling)):
        for h in range(24):
            columns[f"{name}_h{h:02d}"] = (values[:, h] if h < values.shape[1]
                                           else np.full(len(homes), np.nan)).astype(np.float32)
    return pa.table(columns)


def run(scenario, fips, households, start, end, out, n_pumps=1, sizing="percentile", twin=TWIN):
    """For each sizing method, write out/<method>/homes/<date>.parquet for each day and
    out/<method>/county_hourly.csv (all chosen homes added up)."""
    methods = list(SIZINGS) if sizing == "both" else [sizing]
    pumps = load_heat_pumps()
    if not os.path.exists(twin):
        raise FileNotFoundError(f"{twin} is missing" + (": make it with sbatch build_twin.sbatch"
                                                        if twin == RESSTOCK_TWIN else ""))
    homes = load_homes(fips, n_pumps, methods, twin=twin)
    if households == "ehp":
        homes = homes[homes["HVAC_Equipment_Scenario_1"] == HEAT_PUMP].reset_index(drop=True)
    if not len(homes):
        raise ValueError(f"county {fips} has no {households} households")
    for method in methods:
        os.makedirs(f"{out}/{method}/homes", exist_ok=True)
    print(f"county {fips}, {scenario}, {households}: {len(homes)} households, {start} to {end}, "
          f"{n_pumps} heat pump(s), sizing {' and '.join(methods)}, twin {os.path.basename(twin)}", flush=True)

    county = {method: [] for method in methods}
    began, date, days = time.perf_counter(), start, 0
    while date <= end:
        temps, times = load_temps_f(fips, date, homes["climate_key"], scenario)
        for method in methods:
            heating_w, cooling_w = hvac_day(homes, temps, times, date, fips, pumps, n_pumps, method)
            heating, cooling = heating_w / 1000.0, cooling_w / 1000.0
            folder = f"{out}/{method}/homes"
            unfinished = f"{folder}/.unfinished_{date}"
            pq.write_table(day_table(homes, date, heating, cooling), unfinished, compression="zstd")
            os.replace(unfinished, f"{folder}/{date}.parquet")                  # no half-written results
            for h in range(heating.shape[1]):
                county[method].append((str(date), h, len(homes), np.nansum(heating[:, h]),
                                       np.nansum(cooling[:, h])))
        date, days = date + datetime.timedelta(days=1), days + 1
        if date.day == 1 or date > end:
            print(f"  done through {date - datetime.timedelta(days=1)} ({time.perf_counter() - began:.0f} s)",
                  flush=True)

    for method in methods:
        table = pd.DataFrame(county[method],
                             columns=["date", "hour_est", "households", "heating_kwh", "cooling_kwh"])
        table["total_kwh"] = table["heating_kwh"] + table["cooling_kwh"]
        table.to_csv(f"{out}/{method}/county_hourly.csv", index=False)
        per_home = table[["heating_kwh", "cooling_kwh", "total_kwh"]].sum() / (len(homes) * days)
        print(f"{method} sizing, mean kWh per home per day: "
              + ", ".join(f"{k.split('_')[0]} {v:.2f}" for k, v in per_home.items()))
    print("->", out)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scenario", type=lambda s: ALIASES.get(s.lower(), s.lower()),
                    help="baseline, 245 or 585")
    ap.add_argument("fips", type=int, help="Virginia county code, e.g. 51059")
    ap.add_argument("households", type=str.lower, choices=HOUSEHOLDS, help="all, or ehp (heat pump homes only)")
    ap.add_argument("--pumps", type=int, default=1, choices=range(1, 11), metavar="1-10",
                    help="heat pumps averaged per home, closest in size first; default 1")
    ap.add_argument("--sizing", type=str.lower, choices=[*SIZINGS, "both"], default="percentile",
                    help="percentile (design temperature, default), rot (20 Btu/h per sq ft) or both")
    ap.add_argument("--start", type=datetime.date.fromisoformat, default=datetime.date(2020, 1, 1))
    ap.add_argument("--end", type=datetime.date.fromisoformat, help="last day; default: 2020-12-31")
    ap.add_argument("--out", help="output folder; default: results/ inside this model's folder")
    ap.add_argument("--twin", type=str.lower, choices=list(TWINS), default="original",
                    help="original (the loop scripts' twin, default) or resstock (ResStock insulation)")
    args = ap.parse_args(argv)
    if args.scenario not in SCENARIOS:
        ap.error("scenario must be baseline, 245 or 585")
    if args.end is None:
        args.end = datetime.date(2020, 12, 31)
    if not (args.start.year == args.end.year == 2020 and args.start <= args.end):
        ap.error("--start and --end must be days of 2020, in order")
    if not os.path.isdir(f"{TEMPS_DIR}/county_{args.fips}"):
        ap.error(f"no weather for county {args.fips}: this model covers Virginia counties (51...)")
    if args.out is None:
        dates = "" if (args.start, args.end) == (datetime.date(2020, 1, 1), datetime.date(2020, 12, 31)) \
            else f"_{args.start}_{args.end}"
        twin = "" if args.twin == "original" else f"_{args.twin}"
        args.out = (f"{HERE}/results/{args.scenario}/county_{args.fips}_{args.households}"
                    f"_{args.pumps}pumps{dates}{twin}")
    return args


if __name__ == "__main__":
    a = parse()
    run(a.scenario, a.fips, a.households, a.start, a.end, a.out, a.pumps, a.sizing, TWINS[a.twin])
