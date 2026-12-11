import os
import sys
import gc
import time
import datetime
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TWIN_PATH = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Energy_Modeling/Heatpump_new/Process_non_heatpump/process_non_heatpump_preprocess.parquet'
FIPS_LIST_PATH = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/fips_list_non_heatpump.csv'

TEMPS_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/temp_output_non_heatpump'

OUTPUT_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Energy_consumption_parquet_non_heatpump'

BTU_HOUR_TO_WATTS = 0.293071070172222
COP = 1.0 

SETPOINT_COLS = ['TEMPHOME', 'TEMPGONE', 'TEMPNITE',
                 'TEMPHOMEAC', 'TEMPGONEAC', 'TEMPNITEAC']


def to_utc_times(weather_day):
    tl = pd.to_datetime(weather_day['time_local'])
    if tl.dt.tz is None:
        is_dst = (weather_day.groupby([weather_day['climate_key'], tl]).cumcount() == 0).to_numpy()
        tl = tl.dt.tz_localize('America/New_York', ambiguous=is_dst, nonexistent='shift_forward')
    return tl.dt.tz_convert('UTC')


# going to sleep: 11 PM +- 1.5 hr (weekdays), ~midnight +- 2 hr (weekends)
# waking up: 8 AM +- 1.5 hr
def find_sleep_wake_time(df, year, month, day):
    weekday = datetime.datetime(int(year), int(month), int(day)).weekday() <= 4
    if weekday:
        sleep = np.random.normal(23, 1.5, size=len(df)).clip(20, 27)
    else:
        sleep = np.random.normal(23.99, 2, size=len(df)).clip(20, 27)
    df['time_going_sleep'] = np.round(sleep) % 24
    df['time_waking_up'] = np.round(np.random.normal(8, 1.5, size=len(df)).clip(4, 11))


def process_hour(month, day, ts_utc, dt, weather_day):
    ts_utc = pd.Timestamp(ts_utc)
    ts_local = ts_utc.tz_convert('America/New_York')
    hour = ts_local.hour

    # Outdoor temperature for this hour, looked up by climate_key
    w = weather_day.loc[weather_day['time_utc'] == ts_utc, ['climate_key', 'Tair']]
    if w['climate_key'].duplicated().any():
        raise ValueError(f"Duplicate climate_key in weather at {ts_utc}")
    missing = ~dt['climate_key'].isin(w['climate_key'])
    if missing.any():
        raise ValueError(
            f"{missing.sum()} of {len(dt)} households have no weather at {ts_utc}. "
            f"Check that TEMPS_DIR has weather for the non-heat-pump households."
        )
    tair_f = dt['climate_key'].map(w.set_index('climate_key')['Tair']).to_numpy(dtype=float) * 1.8 + 32

    # Indoor setpoint: same NITE / HOME / GONE logic as the heat pump script
    season = 'AC' if int(month) in [4, 5, 6, 7, 8, 9] else ''
    s = dt['time_going_sleep'].to_numpy()
    wk = dt['time_waking_up'].to_numpy()
    is_night = np.where(s > wk, (hour >= s) | (hour < wk), (hour >= s) & (hour < wk))
    at_home = dt[f't{hour}'].fillna(0).to_numpy(dtype=float) > 0

    indoor = np.select(
        [is_night, at_home],
        [dt[f'TEMPNITE{season}'].to_numpy(dtype=float),
         dt[f'TEMPHOME{season}'].to_numpy(dtype=float)],
        default=dt[f'TEMPGONE{season}'].to_numpy(dtype=float),
    )

    delta = indoor - tair_f
    w_loss = dt['HEAT_LOSS_TERM'].to_numpy(dtype=float) * BTU_HOUR_TO_WATTS * np.abs(delta)
    heating_w = np.where(np.isnan(delta), np.nan, np.where(delta > 0, w_loss / COP, 0.0))

    sfx = f'_UTC_TIME_{ts_utc}_NY_TIME_{ts_local}'
    return {
        f'Tair_hour{hour}day{day}{sfx}': tair_f,
        f'indoor_temp{sfx}': indoor,
        f'_W_loss{sfx}': w_loss,
        f'Heating__TIME_{ts_utc}_NY_TIME_{ts_local}': heating_w,
    }


def process_day(year, month, day, dt, hours_list, fips, weather_day):
    np.random.seed(int(fips) * 10000 + int(month) * 100 + int(day))
    find_sleep_wake_time(dt, year, month, day)

    cols = {'climate_key': dt['climate_key'].to_numpy()}
    for ts_utc in hours_list:
        t0 = time.perf_counter()
        cols.update(process_hour(month, day, ts_utc, dt, weather_day))
        print(f"Finished hour {ts_utc} in {time.perf_counter() - t0:.2f} seconds", flush=True)

    out = pd.DataFrame(cols)
    heat_cols = [c for c in out.columns if c.startswith('Heating_')]
    out['daily_heating_Wh'] = out[heat_cols].sum(axis=1, min_count=1)
    out['heating_hours'] = (out[heat_cols] > 0).sum(axis=1)

    path = os.path.join(OUTPUT_DIR, f'county_{fips}',
                        f'Output_Consumption_year{year}_month{month}_day{day}.parquet')
    out.to_parquet(path, index=False)
    print(f"Saved {path}", flush=True)
    gc.collect()


def process_fip(digital_twin_base, temps_dir, fips, month_filter=None):
    print(f"Processing County {fips}", flush=True)
    temperature_path = os.path.join(temps_dir, f'county_{fips}')
    if not os.path.isdir(temperature_path):
        print(f"No temperature data for county {fips}, skipping", flush=True)
        return fips, "skipped"

    os.makedirs(os.path.join(OUTPUT_DIR, f'county_{fips}'), exist_ok=True)
    digital_twin_df = digital_twin_base[digital_twin_base['fips'] == fips].copy()

    def md(f):
        return int(f.split('h')[1].split('d')[0]), int(f.split('y')[1].split('.')[0])

    day_files = sorted([f for f in os.listdir(temperature_path) if f.endswith('.parquet')], key=md)

    for i, file in enumerate(day_files):
        month_f, day_f = md(file)
        if month_filter is not None and month_f != month_filter:
            continue

        frames = []
        for f in day_files[i:i + 2]:
            w = pd.read_parquet(os.path.join(temperature_path, f), columns=['climate_key', 'time_local', 'Tair'])
            w['time_utc'] = to_utc_times(w)
            frames.append(w)
        weather_all = pd.concat(frames, ignore_index=True)
        weather_all['date_est'] = (weather_all['time_utc'] - pd.Timedelta(hours=5)).dt.tz_localize(None).dt.normalize()

        for date_est, weather_day in weather_all.groupby('date_est'):
            if (date_est.month, date_est.day) != (month_f, day_f):
                continue  # that EST date belongs to a different file's turn
            first_key = weather_day['climate_key'].iloc[0]
            hours_list = sorted(weather_day.loc[weather_day['climate_key'] == first_key, 'time_utc'].unique())
            process_day(date_est.year, date_est.month, date_est.day,
                        digital_twin_df, hours_list, fips, weather_day)

        del weather_all, frames
        gc.collect()

    return fips, "done"


if __name__ == "__main__":
    idx = int(sys.argv[1])
    fips_list = pd.read_csv(FIPS_LIST_PATH)['fips'].tolist()

    county_idx, month = divmod(idx, 12)
    month += 1

    if county_idx >= len(fips_list):
        print(f"Array index {idx} is beyond the {len(fips_list)} counties, nothing to do", flush=True)
        sys.exit(0)

    fips = int(fips_list[county_idx])
    start = time.perf_counter()

    keep = ['climate_key', 'fips', 'HEAT_LOSS_TERM'] + [f't{h}' for h in range(24)] + SETPOINT_COLS
    missing_cols = set(keep) - set(pq.read_schema(TWIN_PATH).names)
    if missing_cols:
        raise ValueError(f"Digital twin is missing columns: {sorted(missing_cols)}")

    digit = pd.read_parquet(TWIN_PATH, columns=keep, filters=[('fips', '==', fips)])
    print(f"Loaded {len(digit)} households for county {fips}", flush=True)
    if len(digit) == 0:
        sys.exit(0)

    result = process_fip(digit, TEMPS_DIR, fips, month_filter=month)
    print(result, f"took {time.perf_counter() - start:.1f} seconds", flush=True)