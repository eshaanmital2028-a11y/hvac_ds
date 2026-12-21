"""Checks of hvac_model.py. Reads saved results and writes only to the folder given as the first argument.

1. With the loop scripts' own equipment and ten pumps, it must reproduce their saved results for baseline, SSP245
   and SSP585, with both sizing methods.
2. With the Virginia forest's heat pump homes (what the model runs), every home whose equipment did not change must
   still give the saved results.
3. A short run through run_hvac.sbatch with both sizings: the heat pump homes run alone must equal the same
   homes in an all-households run.
"""
import datetime
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import hvac_model as m

SAVED = {"baseline": m.ROOT + "/Output_HP/EnergyConsumption_parquet_FULL",
         "ssp245": m.ROOT + "/Output_HP/EnergyConsumption_parquet_FULL_SSP245",
         "ssp585": m.ROOT + "/Output_HP/EnergyConsumption_parquet_FULL_SSP585"}
DAYS = [datetime.date(2020, 1, 15), datetime.date(2020, 7, 15)]
SAVED_SIZING = {"percentile": "PROPER_CALC", "rot": "ROT"}


def saved_file(scenario, fips, date):
    return f"{SAVED[scenario]}/county_{fips}/Output_Consumption_year{date.year}_month{date.month}_day{date.day}.parquet"


def against_saved(pumps):
    failed = []
    for scenario in m.SCENARIOS:
        counties = sorted(int(os.path.basename(p)[7:]) for p in glob.glob(f"{SAVED[scenario]}/county_*"))
        counties = [c for c in counties if all(os.path.exists(saved_file(scenario, c, d)) for d in DAYS)][:2]
        if not counties:
            print(f"{scenario}: NOT CHECKED, no saved results for {DAYS}")
            failed.append(scenario)
            continue
        for fips in counties:
            theirs = m.load_homes(fips, 10, list(m.SIZINGS), adoption=None)
            forest = m.load_homes(fips, 10, list(m.SIZINGS))
            unchanged = (theirs["HVAC_Equipment_Scenario_1"] == forest["HVAC_Equipment_Scenario_1"]).to_numpy()
            for date in DAYS:
                temps, times = m.load_temps_f(fips, date, theirs["climate_key"], scenario)
                for sizing, label in SAVED_SIZING.items():
                    names = (f"SCENARIO1_HEATING_{label}", f"AVG_COOLING_{label}", f"SCENARIO1_TOTAL_{label}")
                    columns = [f"{n}_UTC_TIME_{t}_NY_TIME_{t.tz_convert(m.TIMEZONE)}" for n in names for t in times]
                    saved = pq.read_table(saved_file(scenario, fips, date), columns=["climate_key"] + columns)
                    saved = saved.to_pandas().set_index("climate_key")
                    saved = saved.loc[theirs["climate_key"], columns].to_numpy(dtype=float)
                    for what, homes, rows in (("their equipment", theirs, np.ones(len(theirs), bool)),
                                              ("forest, unchanged homes", forest, unchanged)):
                        heating, cooling = m.hvac_day(homes, temps, times, date, fips, pumps, 10, sizing)
                        mine = np.hstack([heating, cooling, heating + cooling])[rows]
                        other = saved[rows]
                        same_gaps = np.array_equal(np.isnan(mine), np.isnan(other))
                        relative = np.nanmax(np.abs(mine - other) / np.maximum(np.abs(other), 1.0))
                        ok = same_gaps and relative < 1e-5
                        print(f"{scenario} {fips} {date} {sizing}, {what}: {int(rows.sum())} homes, largest "
                              f"relative difference {relative:.1e} -> {'ok' if ok else 'DIFFERENT'}", flush=True)
                        if not ok:
                            failed.append(f"{scenario} {fips} {date} {sizing} {what}")
    return failed


def coverage():
    """How many homes the Virginia forest changes, statewide."""
    twin = pd.read_parquet(m.TWIN, columns=["climate_key", "HVAC_Equipment_Scenario_1", "FUELHEAT"])
    found = pd.read_parquet(m.HEAT_PUMP_HOMES, columns=["hid", "heatpump"]).set_index("hid")["heatpump"]
    found = found.reindex(twin["climate_key"])
    before = twin["HVAC_Equipment_Scenario_1"].to_numpy()
    now = np.where(found.to_numpy() == 1, m.HEAT_PUMP, twin["FUELHEAT"].map(m.FUEL_TO_EQUIPMENT).to_numpy(float))
    print(f"homes: {len(twin)}, {int(found.isna().sum())} without a forest result; heat pumps "
          f"{100 * np.mean(before == 1):.1f}% before, {100 * np.mean(now == 1):.1f}% with the Virginia forest; "
          f"equipment changed for {100 * np.mean(now != before):.1f}%", flush=True)


def subsets_and_script(work):
    fips, date, failed = 51009, DAYS[1], []
    for scenario in m.SCENARIOS:
        out = {}
        for households in m.HOUSEHOLDS:
            out[households] = f"{work}/{scenario}_{households}"
            subprocess.run(["bash", os.path.join(m.HERE, "run_hvac.sbatch"), scenario.replace("ssp", ""), str(fips),
                            households, "--pumps", "3", "--sizing", "both", "--start", str(date), "--end", str(date),
                            "--out", out[households]], check=True)
        for sizing in m.SIZINGS:
            every, ehp = (pd.read_parquet(f"{out[h]}/{sizing}/homes/{date}.parquet") for h in m.HOUSEHOLDS)
            same = every[every["equipment"] == m.HEAT_PUMP].reset_index(drop=True)
            ok = same.equals(ehp)
            print(f"{scenario} {sizing}: {len(ehp)} of {len(every)} homes are ehp; their results equal the "
                  f"all-homes run -> {'ok' if ok else 'DIFFERENT'}; homes with cooling "
                  f"{100 * (every['cooling_kwh'] > 0).mean():.1f}%", flush=True)
            if not ok:
                failed.append(f"ehp {scenario} {sizing}")
    return failed


if __name__ == "__main__":
    coverage()
    failed = against_saved(m.load_heat_pumps()) + subsets_and_script(sys.argv[1])
    print("\nALL CHECKS PASSED" if not failed else f"\nFAILED: {failed}")
    sys.exit(1 if failed else 0)
