
import os
import re
import pandas as pd
import pyarrow.parquet as pq
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

input_hp = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/EnergyConsumption_parquet_ssp_245'

output_dir_heatpump = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Aggregations/Monthly_heatpump_heating_ssp_245'

OUTPUT_FILE = 'monthly_heatpump_heating.parquet'

MONTHS = [(2020, m) for m in range(1, 13)] + [(2019, 12)]

DATE_RE = re.compile(r'year(\d{4})_month(\d{1,2})_day(\d{1,2})\.parquet$')

HEAT_PREFIX = 'Heating__TIME_'


def process_day(path):

    cols = [
        c for c in pq.read_schema(path).names
        if c.startswith(HEAT_PREFIX)
    ]

    if not cols:
        raise ValueError(f"No {HEAT_PREFIX} columns in {path}")

    df = pd.read_parquet(
        path,
        columns=['climate_key'] + cols
    ).set_index('climate_key')

    if not df.index.is_unique:
        raise ValueError(f"Duplicate climate_key in {path}")

    # Each column is the average W over one hour, so the row sum is Wh
    return pd.DataFrame({
        'heating_Wh': df.sum(axis=1, min_count=1),
        'hours': df.notna().sum(axis=1),
        'peak_W': df.max(axis=1),
    })


def process_month(county_dir, file_list):

    days = pd.concat([
        process_day(os.path.join(county_dir, f))
        for f in file_list
    ])

    g = days.groupby(level='climate_key')

    out = pd.DataFrame({
        'n_days': g.size(),
        'n_hours': g['hours'].sum(),
        'total_heating_kWh': g['heating_Wh'].sum(min_count=1) / 1000,
        'peak_hourly_heating_W': g['peak_W'].max(),
    })

    has_hours = out['n_hours'] > 0

    out['mean_hourly_heating_W'] = (
        out['total_heating_kWh'] * 1000 / out['n_hours']
    ).where(has_hours)

    out['mean_daily_heating_kWh'] = (
        out['total_heating_kWh'] / out['n_days']
    )

    return out.reset_index()


def process_county(county):

    county_dir = os.path.join(input_hp, county)

    try:
        by_month = defaultdict(list)

        for f in os.listdir(county_dir):
            m = DATE_RE.search(f)

            if m and not f.startswith('.'):
                by_month[
                    (int(m.group(1)), int(m.group(2)))
                ].append(f)

        frames = []

        for year, month in MONTHS:
            files = sorted(
                by_month.get((year, month), [])
            )

            if not files:
                continue

            mdf = process_month(county_dir, files)

            mdf.insert(0, 'year', year)
            mdf.insert(1, 'month', month)

            frames.append(mdf)

        if not frames:
            return None, f"[hp] {county}: no day files"

        result = pd.concat(frames, ignore_index=True)

        result.insert(
            0,
            'fips',
            county.split('_')[-1]
        )

        msg = (
            f"[hp] {county}: {len(frames)} months, "
            f"{result['climate_key'].nunique()} households"
        )

        return result, msg

    except Exception as e:
        return None, f"[hp] ERROR {county}: {e!r}"


def main():

    cpus_per_task = int(
        os.environ.get('SLURM_CPUS_PER_TASK', 1)
    )

    os.makedirs(output_dir_heatpump, exist_ok=True)

    counties = [
        county
        for county in sorted(os.listdir(input_hp))
        if os.path.isdir(os.path.join(input_hp, county))
    ]

    print(
        f"{len(counties)} county tasks on {cpus_per_task} workers",
        flush=True
    )

    collected = []

    with ProcessPoolExecutor(
        max_workers=cpus_per_task
    ) as executor:

        for df, msg in executor.map(process_county, counties):

            print(msg, flush=True)

            if df is not None:
                collected.append(df)

    if not collected:
        print("No heat-pump results generated", flush=True)
        return

    combined = pd.concat(
        collected,
        ignore_index=True
    )

    path = os.path.join(
        output_dir_heatpump,
        OUTPUT_FILE
    )

    combined.to_parquet(
        path,
        index=False
    )

    print(
        f"Saved {len(combined)} rows from "
        f"{combined['fips'].nunique()} counties to {path}",
        flush=True
    )


if __name__ == "__main__":
    main()