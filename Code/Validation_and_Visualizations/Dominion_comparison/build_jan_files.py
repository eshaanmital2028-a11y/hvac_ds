"""January 2020 hourly load, one row per household per day, for heat pump and electric resistance.

Output columns:
  system       'heat_pump' or 'electric_resistance'
  fips, climate_key, date (EST day)
  hour_0 ... hour_23   average input power in that EST hour, in W (= Wh used in that hour)
  daily_kWh            sum of the 24 hours / 1000

Heat pump hours come from AVG_TOTAL_INPUT_W_<METHOD> (heating + cooling input, averaged over
the 10 heat pumps). Electric resistance files have no AVG_TOTAL_INPUT_W columns; their hourly
input is the Heating__TIME_ columns (COP = 1, heating hours only).

Run in the miniforge/xgb-env environment with a current pandas.
Load the result with: pd.read_parquet(OUTPUT_FILE)
"""
import os
import re
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor

cpu_count = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))

HP_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/EnergyConsumption_parquet'
ER_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Energy_consumption_parquet_non_heatpump'
OUTPUT_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Aggregations/January_hourly'
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'january_2020_hourly_load.parquet')

YEAR, MONTH = 2020, 1
HP_METHOD = 'PROPER_CALC'   # or 'ROT'

SOURCES = {
    'heat_pump': (HP_DIR, f'AVG_TOTAL_INPUT_W_{HP_METHOD}_UTC_TIME_'),
    'electric_resistance': (ER_DIR, 'Heating__TIME_'),
}

HOUR_COLS = [f'hour_{h}' for h in range(24)]
# The first TIME_<date> <hour> in each column name is the UTC timestamp
UTC_HOUR_RE = re.compile(r'TIME_\d{4}-\d{2}-\d{2} (\d{2})')
FILE_RE = re.compile(rf'year{YEAR}_month{MONTH}_day(\d{{1,2}})\.parquet$')


def read_day(path, prefix):
    names = pq.read_schema(path).names
    cols = [c for c in names if c.startswith(prefix)]
    rename = {}
    for c in cols:
        m = UTC_HOUR_RE.search(c)
        if not m:
            raise ValueError(f"Unexpected column name in {path}: {c}")
        rename[c] = f'hour_{(int(m.group(1)) - 5) % 24}'  # EST hour from UTC
    if len(cols) != 24 or len(set(rename.values())) != 24:
        sample = [n for n in names if 'TIME_' in n][:3]
        raise ValueError(f"Expected 24 '{prefix}' columns in {path}, found {len(cols)}. "
                         f"Example columns: {sample}")

    df = pd.read_parquet(path, columns=['climate_key'] + cols).rename(columns=rename)
    hours = df[HOUR_COLS].to_numpy(dtype=np.float64)
    out = df[['climate_key']].copy()
    for i, c in enumerate(HOUR_COLS):
        out[c] = hours[:, i].astype(np.float32)
    # min_count behaviour: a household-day with no data at all stays NaN
    daily = np.where(np.isnan(hours).all(axis=1), np.nan, np.nansum(hours, axis=1) / 1000)
    out['daily_kWh'] = daily.astype(np.float32)
    return out


def process_county(task):
    """Write one county's January rows to a temp file. Returns (path or None, message)."""
    system, county = task
    in_dir, prefix = SOURCES[system]
    county_dir = os.path.join(in_dir, county)
    fips = county.split('_')[-1]
    tmp_path = os.path.join(OUTPUT_DIR, 'by_county', f'{system}_{county}.parquet')

    files = []
    for f in os.listdir(county_dir):
        m = FILE_RE.search(f)
        if m and not f.startswith('.'):
            files.append((int(m.group(1)), f))
    if not files:
        return None, f"[{system}] {county}: no January files"

    writer = None
    try:
        for day, f in sorted(files):
            df = read_day(os.path.join(county_dir, f), prefix)
            df.insert(0, 'system', system)
            df.insert(1, 'fips', fips)
            df.insert(3, 'date', pd.Timestamp(YEAR, MONTH, day))
            table = pa.Table.from_pandas(df, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, table.schema)
            writer.write_table(table.cast(writer.schema))
    except Exception as e:
        if writer is not None:
            writer.close()
        return None, f"[{system}] ERROR {county}: {e!r}"
    writer.close()
    return tmp_path, f"[{system}] {county}: {len(files)} days"


def main():
    os.makedirs(os.path.join(OUTPUT_DIR, 'by_county'), exist_ok=True)

    tasks = []
    for system, (in_dir, _) in SOURCES.items():
        for county in sorted(os.listdir(in_dir)):
            if os.path.isdir(os.path.join(in_dir, county)):
                tasks.append((system, county))
    print(f"{len(tasks)} county tasks on {cpu_count} workers", flush=True)

    paths = []
    with ProcessPoolExecutor(max_workers=cpu_count) as executor:
        for path, msg in executor.map(process_county, tasks):
            print(msg, flush=True)
            if path:
                paths.append(path)

    # Combine one county at a time so memory stays small
    writer = None
    for p in sorted(paths):
        table = pq.read_table(p)
        if writer is None:
            writer = pq.ParquetWriter(OUTPUT_FILE, table.schema)
        writer.write_table(table.cast(writer.schema))
        del table
    if writer is not None:
        writer.close()
    print(f"Saved {OUTPUT_FILE} from {len(paths)} county files", flush=True)

    # Quick summary, accumulated in float64
    pf = pq.ParquetFile(OUTPUT_FILE)
    sums, counts = {}, {}
    for b in pf.iter_batches(columns=['system', 'daily_kWh'], batch_size=2_000_000):
        d = b.to_pandas()
        g = d.groupby('system')['daily_kWh']
        for s, v in g.sum().items():
            sums[s] = sums.get(s, 0.0) + float(v)
        for s, v in g.count().items():
            counts[s] = counts.get(s, 0) + int(v)
    for s in sums:
        print(f"{s}: {counts[s]:,} household-days, mean {sums[s] / counts[s]:.2f} kWh/day", flush=True)


if __name__ == '__main__':
    main()