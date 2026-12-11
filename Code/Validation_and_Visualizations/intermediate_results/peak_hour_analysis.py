"""
Peak-hour and high-demand-hour analysis for statewide residential HVAC electricity.

Step 1  Build the statewide hourly HVAC load for every climate (2020, SSP2-4.5, SSP5-8.5) and
        adoption scenario by summing each hourly column over all households and counties.
Step 2  Report the peak hour for each climate x metric and the single worst hour overall.
Step 3  Set a high-demand threshold at the 95th percentile of hourly TOTAL HVAC load in the
        baseline case (2020 climate, Scenario 1), keep it fixed, and count the hours above it
        in every climate x adoption scenario (all year, winter Dec-Feb, summer Jun-Aug).

Outputs (in OUTPUT):
  statewide_hourly.parquet        full statewide hourly series (reused with --reuse)
  peak_hours.csv                  peak hour for each climate x metric
  hours_above_threshold.csv       hours above the P95 threshold for each climate x scenario

Units: values are summed exactly like the summary.csv script and multiplied by UNIT_SCALE,
so they are in the same units as summary.csv (GWh). An hourly value in GWh is the average
load in GW over that hour. The script prints peak-day totals rebuilt from the hourly data;
they should match max_all_households in summary.csv.

Usage:
  python3 peak_hour_analysis.py            # read all parquet files, then analyse
  python3 peak_hour_analysis.py --reuse    # skip step 1 and reuse statewide_hourly.parquet
"""

import argparse
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import pyarrow.parquet as pq

# --------------------------------------------------------------------------- settings
INPUT_BASE = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP'
OUTPUT = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/Climate_Modeling'

CLIMATES = {
    '2020 climate': 'EnergyConsumption_parquet_FULL',
    'SSP2-4.5': 'EnergyConsumption_parquet_FULL_SSP245',
    'SSP5-8.5': 'EnergyConsumption_parquet_FULL_SSP585',
}
BASELINE_CLIMATE = '2020 climate'
BASELINE_SCENARIO = 1
PERCENTILE = 0.95

YEAR = '2020'
UNIT_SCALE = 1e-9         # raw sums -> GWh; must match the conversion used for summary.csv
UNIT_LABEL = 'GWh'
LOCAL_TZ = 'America/New_York'

WINTER_MONTHS = (12, 1, 2)
SUMMER_MONTHS = (6, 7, 8)

# metric name -> column prefix (the hour suffix follows the prefix)
PREFIXES = {'cooling': 'AVG_COOLING_PROPER_CALC_UTC_TIME_'}
for _i in range(1, 4):
    PREFIXES[f'heating_scenario{_i}'] = f'SCENARIO{_i}_HEATING_PROPER_CALC_UTC_TIME_'
    PREFIXES[f'total_scenario{_i}'] = f'SCENARIO{_i}_TOTAL_PROPER_CALC_UTC_TIME_'

DAY_RE = re.compile(r'year(\d{4})_month(\d{1,2})_day(\d{1,2})')
HOURLY_PATH = os.path.join(OUTPUT, 'statewide_hourly.parquet')


# =========================================================================== step 1
def column_map(names):
    """Map each wanted parquet column to (metric, hour_suffix)."""
    out = {}
    for col in names:
        for metric, prefix in PREFIXES.items():
            if prefix in col:
                out[col] = (metric, col.split(prefix, 1)[1])
                break
    return out


def process_county(climate, county_dir):
    """Long DataFrame for one county: climate, month, day, metric, hour, value (summed over households)."""
    records = []
    day_files = sorted(f for f in os.listdir(county_dir) if YEAR in f and f.endswith('.parquet'))

    for fname in day_files:
        m = DAY_RE.search(fname)
        if m is None:
            print(f'Skipping file with unrecognised name: {fname}', flush=True)
            continue
        month, day = int(m.group(2)), int(m.group(3))

        path = os.path.join(county_dir, fname)
        cmap = column_map(pq.ParquetFile(path).schema.names)
        if not cmap:
            continue

        sums = pq.read_table(path, columns=list(cmap)).to_pandas().sum(axis=0)
        for col, value in sums.items():
            metric, hour = cmap[col]
            records.append((climate, month, day, metric, hour, float(value)))

    return pd.DataFrame(records, columns=['climate', 'month', 'day', 'metric', 'hour', 'value'])


def add_timestamps(df):
    """Add UTC and local timestamps when the hour suffix is an integer hour (0-23)."""
    hour_num = pd.to_numeric(df['hour'], errors='coerce')
    date = pd.to_datetime(dict(year=int(YEAR), month=df['month'], day=df['day']), errors='coerce')
    utc = (date + pd.to_timedelta(hour_num, unit='h')).dt.tz_localize('UTC')
    df['time_utc'] = utc
    df['time_local'] = utc.dt.tz_convert(LOCAL_TZ)
    return df


def build_statewide_hourly():
    jobs = []
    for climate, folder in CLIMATES.items():
        root = os.path.join(INPUT_BASE, folder)
        for county in sorted(os.listdir(root)):
            county_dir = os.path.join(root, county)
            if os.path.isdir(county_dir):
                jobs.append((climate, county_dir))

    max_workers = int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count()))
    print(f'{len(jobs)} county folders across {len(CLIMATES)} climates, {max_workers} workers', flush=True)

    parts = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_county, c, d): (c, d) for c, d in jobs}
        for n, future in enumerate(as_completed(futures), 1):
            climate, county_dir = futures[future]
            parts.append(future.result())          # raises if a county failed
            print(f'[{n}/{len(jobs)}] {climate}: {os.path.basename(county_dir)}', flush=True)

    hourly = (
        pd.concat(parts, ignore_index=True)
        .groupby(['climate', 'metric', 'month', 'day', 'hour'], as_index=False)['value']
        .sum()
    )
    hourly['value'] *= UNIT_SCALE
    hourly = add_timestamps(hourly)

    os.makedirs(OUTPUT, exist_ok=True)
    hourly.to_parquet(HOURLY_PATH, index=False)
    print(f'Saved {HOURLY_PATH}', flush=True)
    return hourly


# =========================================================================== step 2
def describe(row):
    when = f"{int(row['month']):02d}/{int(row['day']):02d} (month/day), hour suffix '{row['hour']}'"
    if pd.notna(row.get('time_local')):
        when += (f" = {row['time_utc']:%Y-%m-%d %H:%M} UTC"
                 f" = {row['time_local']:%Y-%m-%d %H:%M %Z}")
    return f"{row['climate']:<13} {row['metric']:<18} {row['value']:,.4f} {UNIT_LABEL}  at {when}"


def peak_hours(hourly):
    daily = hourly.groupby(['climate', 'metric', 'month', 'day'], as_index=False)['value'].sum()
    peak_day = daily.loc[daily.groupby(['climate', 'metric'])['value'].idxmax()]
    print(f'\nPeak-day totals rebuilt from hourly data ({UNIT_LABEL}) -- should match summary.csv:')
    print(peak_day.to_string(index=False))

    peaks = hourly.loc[hourly.groupby(['climate', 'metric'])['value'].idxmax()]
    peaks = peaks.sort_values(['metric', 'climate']).reset_index(drop=True)

    print(f'\nPeak hour per climate and metric ({UNIT_LABEL} in that hour = average GW over the hour):')
    for _, row in peaks.iterrows():
        print('  ' + describe(row))

    print('\n=== Peak hour across ALL climates and adoption scenarios ===')
    for label, prefix in [('Total load', 'total_scenario'),
                          ('Heating', 'heating_scenario'),
                          ('Cooling', 'cooling')]:
        subset = hourly[hourly['metric'].str.startswith(prefix)]
        print(f'{label:<11} ' + describe(subset.loc[subset['value'].idxmax()]))

    peaks.to_csv(os.path.join(OUTPUT, 'peak_hours.csv'), index=False)
    return peaks


# =========================================================================== step 3
def hours_above_threshold(hourly):
    total = hourly[hourly['metric'].str.startswith('total_scenario')].copy()
    total['Scenario'] = total['metric'].str[-1].astype(int)

    ref = total.loc[(total['climate'] == BASELINE_CLIMATE) & (total['Scenario'] == BASELINE_SCENARIO), 'value']
    threshold = ref.quantile(PERCENTILE)
    print(f'\nHigh-demand threshold: P{PERCENTILE*100:.0f} of hourly total HVAC load in '
          f'{BASELINE_CLIMATE}, Scenario {BASELINE_SCENARIO} = {threshold:,.4f} {UNIT_LABEL}/h '
          f'(= {threshold:,.3f} GW average), from {len(ref):,} hours')

    total['above'] = total['value'] > threshold
    total['season'] = 'other'
    total.loc[total['month'].isin(WINTER_MONTHS), 'season'] = 'winter'
    total.loc[total['month'].isin(SUMMER_MONTHS), 'season'] = 'summer'

    grp = total.groupby(['climate', 'Scenario'])
    result = pd.DataFrame({
        'n_hours': grp.size(),
        'hours_above': grp['above'].sum(),
        'hours_above_winter': total[total['season'] == 'winter'].groupby(['climate', 'Scenario'])['above'].sum(),
        'hours_above_summer': total[total['season'] == 'summer'].groupby(['climate', 'Scenario'])['above'].sum(),
        'peak_GWh_per_h': grp['value'].max(),
        'mean_excess_above_threshold': total[total['above']].groupby(['climate', 'Scenario'])['value'].mean() - threshold,
    }).fillna({'hours_above_winter': 0, 'hours_above_summer': 0}).reset_index()

    result['threshold_GWh_per_h'] = threshold
    result['pct_hours_above'] = 100 * result['hours_above'] / result['n_hours']
    for c in ['hours_above', 'hours_above_winter', 'hours_above_summer']:
        result[c] = result[c].astype(int)

    order = {c: i for i, c in enumerate(CLIMATES)}
    result = result.sort_values(['climate', 'Scenario'], key=lambda s: s.map(order) if s.name == 'climate' else s)

    print('\nHours above the threshold (rows: climate, columns: adoption scenario):')
    print(result.pivot(index='climate', columns='Scenario', values='hours_above')
                .reindex(list(CLIMATES)).to_string())
    print('\nDetail:')
    print(result.to_string(index=False))

    result.to_csv(os.path.join(OUTPUT, 'hours_above_threshold.csv'), index=False)
    return result


# =========================================================================== main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse', action='store_true',
                        help='reuse statewide_hourly.parquet instead of re-reading all county files')
    args = parser.parse_args()

    if args.reuse and os.path.exists(HOURLY_PATH):
        print(f'Reusing {HOURLY_PATH}', flush=True)
        hourly = pd.read_parquet(HOURLY_PATH)
    else:
        hourly = build_statewide_hourly()

    n_hours = hourly.groupby(['climate', 'metric']).size()
    print(f'\nHours per climate x metric: min {n_hours.min()}, max {n_hours.max()} '
          f'(2020 has 8,784 hours)')

    peak_hours(hourly)
    hours_above_threshold(hourly)
    print(f'\nSaved peak_hours.csv and hours_above_threshold.csv to {OUTPUT}')


if __name__ == '__main__':
    main()
