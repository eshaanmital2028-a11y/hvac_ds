import os
import re
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor

cpu_count = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))

output_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Aggregations/Daily_load_profiles'
er_input_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Energy_consumption_parquet_non_heatpump'
hp_input_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/EnergyConsumption_parquet'

OUTPUTS = {
    'er': 'er_nonheatpump_heating_profiles.parquet',
    'hp': 'proper_calc_heating_profiles.parquet',  
}

HOUR_COLS = [f'hour_{h}' for h in range(24)]

# Column looks like: Heating__TIME_2020-10-01 05:00:00+00:00_NY_TIME_2020-10-01 01:00:00-04:00
HOUR_RE = re.compile(r'^Heating__TIME_\d{4}-\d{2}-\d{2} (\d{2})')
DATE_RE = re.compile(r'year(\d{4})_month(\d{1,2})_day(\d{1,2})')


def skip_file(name):
    # These aren't full EST days
    return (not name.endswith('.parquet')) or name.startswith('.') \
        or 'year2019' in name or 'year2020_month12_day31' in name


def read_day(path, date, fips):
    heat_cols = [c for c in pq.read_schema(path).names if c.startswith('Heating__TIME_')]
    df = pd.read_parquet(path, columns=['climate_key'] + heat_cols)

    rename = {}
    for c in heat_cols:
        m = HOUR_RE.match(c)
        if not m:
            raise ValueError(f"Unexpected column name in {path}: {c}")
        rename[c] = f'hour_{(int(m.group(1)) - 5) % 24}'  # EST hour from UTC
    if len(set(rename.values())) != len(heat_cols):
        raise ValueError(f"Duplicate EST hours in {path}")

    df = df.rename(columns=rename).reindex(columns=['climate_key'] + HOUR_COLS)
    df[HOUR_COLS] = df[HOUR_COLS].round(3).astype(np.float32)
    df.insert(0, 'fips', fips)
    df.insert(2, 'date', date)
    return df


def process_county(task):
    label, in_dir, county = task
    county_dir = os.path.join(in_dir, county)
    if not os.path.isdir(county_dir):
        print(f"[{label}] no folder for {county}, skipping", flush=True)
        return label, None

    fips = county.split('_')[-1]
    out_path = os.path.join(output_dir, f'{label}_by_county', f'{county}.parquet')
    writer = None
    n_days = 0
    try:
        for f in sorted(os.listdir(county_dir)):
            if skip_file(f):
                continue
            m = DATE_RE.search(f)
            if not m:
                continue
            date = pd.Timestamp(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            table = pa.Table.from_pandas(read_day(os.path.join(county_dir, f), date, fips),
                                         preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema)
            writer.write_table(table.cast(writer.schema))
            n_days += 1
    except Exception as e:
        print(f"[{label}] ERROR in {county}: {e!r}", flush=True)
        if writer is not None:
            writer.close()
        return label, None
    if writer is not None:
        writer.close()
    print(f"[{label}] {county}: {n_days} days", flush=True)
    return label, out_path if n_days else None


def combine(paths, out_path):
    writer = None
    for p in sorted(paths):
        table = pq.read_table(p)
        if writer is None:
            writer = pq.ParquetWriter(out_path, table.schema)
        writer.write_table(table.cast(writer.schema))
        del table
    if writer is not None:
        writer.close()


def main():
    for label in OUTPUTS:
        os.makedirs(os.path.join(output_dir, f'{label}_by_county'), exist_ok=True)

    tasks = []
    for label, in_dir in (('er', er_input_dir), ('hp', hp_input_dir)):
        for county in sorted(os.listdir(in_dir)):
            if os.path.isdir(os.path.join(in_dir, county)):
                tasks.append((label, in_dir, county))
    print(f"{len(tasks)} county tasks on {cpu_count} workers", flush=True)

    done = {label: [] for label in OUTPUTS}
    with ProcessPoolExecutor(max_workers=cpu_count) as executor:
        for label, path in executor.map(process_county, tasks):
            if path:
                done[label].append(path)

    for label, fname in OUTPUTS.items():
        print(f"Combining {len(done[label])} {label} counties into {fname}", flush=True)
        combine(done[label], os.path.join(output_dir, fname))


if __name__ == '__main__':
    main()