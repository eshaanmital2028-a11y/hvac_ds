import os
import time
import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed
from pathlib import Path

OUTPUT_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/temp_output_FULL'
SEED = 100
ROOT = "/project/bii_nssac/EnergyModelling/HeatPump"
HERE = Path(__file__).resolve().parent.parent
SQFT_ENSEMBLE_FILE = 'VA_sqft_solar_ensemble_model.csv'
BASE_SYNTHETIC_POPULATION_WITH_RF_RESULTS = 'virginia_synthetic_households_full_results.csv'
folder_path = '/scratch/hub3nm/Energy_Use_digital_twin/NLDAS'
ALL_TEMPERATURES_2020  = 'all_temperatures_2020.parquet'
np.random.seed(SEED)



start_time = time.perf_counter()
print("The Script has Started", flush=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

df_sqft = pd.read_csv(os.path.join(HERE, "Other_Inputs_Preprocessing", SQFT_ENSEMBLE_FILE)) #This is the digital_twin with square footage
df_synthetic_base = pd.read_csv(os.path.join(HERE, "Other_Inputs_Preprocessing", BASE_SYNTHETIC_POPULATION_WITH_RF_RESULTS)) #This is the EHP Digital twin
digital_twin = pd.merge(df_synthetic_base, df_sqft, on='hid', validate='one_to_one')

assert len(digital_twin) == len(df_sqft), "length mismatch between sqft and digital_twin"

digital_twin['climate_key'] = digital_twin['hid'].copy()
def to_nldas_grid(coord):
    return np.round((coord - 1/16) / (1/8)) * (1/8) + 1/16


digital_twin['lat_climate'] = to_nldas_grid(digital_twin['residence_latitude_x'])
digital_twin['lon_climate'] = to_nldas_grid(digital_twin['residence_longitude_x'])

digital_twin.to_parquet(os.path.join(OUTPUT_DIR, 'digital_twin_reference.parquet'), index=False)
print("Finished generating digital twin with square footage and heat pump households", flush=True)

dt_keys = digital_twin[['climate_key', 'lat_climate', 'lon_climate', 'fips']]
files = sorted(f for f in os.listdir(folder_path) if not f.startswith('.'))
print(len(files), "NLDAS files found", flush=True)

frames = []
for i, filename in enumerate(files, 1):
    with xr.open_dataset(os.path.join(folder_path, filename), engine="netcdf4") as data_set:
        temp_df = (data_set['Tair'] - 273.15).to_dataframe().reset_index()
    temp_df['time'] = pd.to_datetime(temp_df['time'], utc=True)
    frames.append(temp_df)
    print(f"Loaded {i}/{len(files)}", flush=True)

all_temperatures_2020 = pd.concat(frames, ignore_index=True)
del frames

used_cells = dt_keys[['lat_climate', 'lon_climate']].drop_duplicates()
all_temperatures_2020 = all_temperatures_2020.merge(
    used_cells, left_on=['lat', 'lon'], right_on=['lat_climate', 'lon_climate'], how='inner'
).drop(columns=['lat_climate', 'lon_climate'])

all_temperatures_2020['time_local'] = all_temperatures_2020['time'].dt.tz_convert('America/New_York')
all_temperatures_2020['local_month'] = all_temperatures_2020['time_local'].dt.month
all_temperatures_2020['local_day'] = all_temperatures_2020['time_local'].dt.day

all_temperatures_2020.to_parquet(os.path.join(OUTPUT_DIR, ALL_TEMPERATURES_2020), index=False)

hours = (all_temperatures_2020[['time']].drop_duplicates()
         .sort_values('time').reset_index(drop=True))
hours['hour_index'] = hours.index
hours['time_local'] = hours['time'].dt.tz_convert('America/New_York')
hours['local_month'] = hours['time_local'].dt.month
hours['local_day'] = hours['time_local'].dt.day
hours['local_hour'] = hours['time_local'].dt.hour
hours = hours.sort_values(by=['local_month', 'local_day', 'local_hour'])
hours.to_parquet(os.path.join(OUTPUT_DIR, 'hour_index.parquet'), index=False)

print(dt_keys['fips'].nunique(), "Virginia has this many distinct codes FIPS", flush=True)

def process_county(fips, county_keys, county_temps):
    time_start = time.perf_counter()

    county_dir = os.path.join(OUTPUT_DIR, f'county_{fips}')
    os.makedirs(county_dir, exist_ok=True)

    for (mth, dy), day_temps in county_temps.groupby(['local_month', 'local_day']):
        df_merged = pd.merge(
            county_keys,
            day_temps.drop(columns=['local_month', 'local_day']),
            left_on=['lat_climate', 'lon_climate'],
            right_on=['lat', 'lon'],
            how='left',
        )
        df_merged.to_parquet(
            os.path.join(county_dir, f'temps_month{mth}day{dy}.parquet'),
            compression='snappy', index=False,
        )
        del df_merged

    elapsed = time.perf_counter() - time_start
    print(f"County {fips}: {len(county_keys)} households, {elapsed:.1f} seconds", flush=True)
    return fips


def county_tasks():

    
    
    for fips, county_keys in dt_keys.groupby('fips'):
        
        
        cells = county_keys[['lat_climate', 'lon_climate']].drop_duplicates()
        county_temps = all_temperatures_2020.merge(
            cells, left_on=['lat', 'lon'], right_on=['lat_climate', 'lon_climate'], how='inner'
        ).drop(columns=['lat_climate', 'lon_climate'])
        yield delayed(process_county)(fips, county_keys, county_temps) #saves everything for the nxt function


n_jobs = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
print(f"Running with {n_jobs} parallel workers", flush=True)

results = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(county_tasks())

end_time = time.perf_counter()
print(f"Finished {len(results)} counties. Running the script took {end_time - start_time:.1f} seconds", flush=True)

