import sys
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import s3fs
from concurrent.futures import ThreadPoolExecutor, as_completed

BUCKET = ('oedi-data-lake/nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/'
          '2025/resstock_amy2018_release_1')
META_PATH = f'{BUCKET}/metadata_and_annual_results/by_state/full/parquet/state=VA/VA_upgrade0.parquet'
TS_DIR = f'{BUCKET}/timeseries_individual_buildings/by_state/upgrade=0/state=VA'
OUT_PATH = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/ResStock/resstock_va_hp_vectors.npz'
N_THREADS = 16

KWH_TO_W = 1000.0              
KBTU_TO_W = 1000.0 * 0.293071  
E = '.energy_consumption..kwh'
GROUPS = {
    'hp_heating_w':   (['out.electricity.heating' + E], KWH_TO_W),
    'backup_w':       (['out.electricity.heating_hp_bkup' + E,
                        'out.electricity.heating_hp_bkup_fa' + E], KWH_TO_W),
    'cooling_w':      (['out.electricity.cooling' + E], KWH_TO_W),
    'fans_pumps_w':   (['out.electricity.heating_fans_pumps' + E,
                        'out.electricity.cooling_fans_pumps' + E], KWH_TO_W),
    'load_heating_w': (['out.load.heating.energy_delivered..kbtu'], KBTU_TO_W),
    'load_cooling_w': (['out.load.cooling.energy_delivered..kbtu'], KBTU_TO_W),
}
TEMP_COL = 'out.outdoor_air_drybulb_temp..c'
SOLAR_COL = 'out.weather.direct_normal_solar_radiation..watt_per_m2'
READ_COLS = ['timestamp', TEMP_COL, SOLAR_COL] + [c for cols, _ in GROUPS.values() for c in cols]
ARRAY_NAMES = list(GROUPS) + ['outdoor_temp_f', 'solar_dni']

fs = s3fs.S3FileSystem(anon=True)


def load_building(bid):
    path = f'{TS_DIR}/{bid}-0.parquet'
    for attempt in range(3):
        try:
            with fs.open(path, 'rb') as f:
                ts = pq.read_table(f, columns=READ_COLS).to_pandas()
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))

    start = pd.to_datetime(ts['timestamp']) - pd.Timedelta(minutes=15)
    hour = start.dt.floor('h')

    out = {}
    for name, (cols, factor) in GROUPS.items():
        hourly = ts[cols].sum(axis=1).groupby(hour).sum()
        if len(hourly) != 8760:
            raise ValueError(f'{bid}: {len(hourly)} hours, expected 8760')
        out[name] = (hourly.to_numpy() * factor).reshape(365, 24).astype(np.float32)

    temp_f = ts[TEMP_COL].groupby(hour).mean().to_numpy() * 1.8 + 32
    out['outdoor_temp_f'] = temp_f.reshape(365, 24).astype(np.float32)
    out['solar_dni'] = ts[SOLAR_COL].groupby(hour).mean().to_numpy().reshape(365, 24).astype(np.float32)
    return bid, out


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None

    meta = pd.read_parquet(f's3://{META_PATH}', storage_options={'anon': True},
                           columns=['bldg_id', 'weight', 'in.county', 'in.county_name',
                                    'in.hvac_heating_type'])
    hp = meta[meta['in.hvac_heating_type'].isin(['Ducted Heat Pump', 'Non-Ducted Heat Pump'])]
    hp = hp.reset_index(drop=True)
    if limit:
        hp = hp.iloc[:limit]
    n = len(hp)
    print(f'{n} heat pump models, represented weight {hp["weight"].sum():,.0f}', flush=True)

    arrays = {name: np.full((n, 365, 24), np.nan, dtype=np.float32) for name in ARRAY_NAMES}
    row_of = {bid: i for i, bid in enumerate(hp['bldg_id'])}
    failed = []

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=N_THREADS) as pool:
        futures = {pool.submit(load_building, bid): bid for bid in hp['bldg_id']}
        for done, fut in enumerate(as_completed(futures), 1):
            bid = futures[fut]
            try:
                _, out = fut.result()
                for name in ARRAY_NAMES:
                    arrays[name][row_of[bid]] = out[name]
            except Exception as e:
                failed.append(bid)
                print(f'FAILED {bid}: {e}', flush=True)
            if done % 100 == 0 or done == n:
                print(f'{done}/{n} done, {time.perf_counter() - start:.0f}s elapsed', flush=True)

    dates = pd.date_range('2018-01-01', periods=365, freq='D').strftime('%Y-%m-%d').to_numpy()
    np.savez_compressed(
        OUT_PATH,
        bldg_id=hp['bldg_id'].to_numpy(),
        weight=hp['weight'].to_numpy(),
        county=hp['in.county'].astype(str).to_numpy(),
        county_name=hp['in.county_name'].astype(str).to_numpy(),
        heating_type=hp['in.hvac_heating_type'].astype(str).to_numpy(),
        dates=dates,
        failed=np.array(failed),
        **arrays,
    )
    print(f'Saved to {OUT_PATH} ({len(failed)} failures)', flush=True)


if __name__ == '__main__':
    main()