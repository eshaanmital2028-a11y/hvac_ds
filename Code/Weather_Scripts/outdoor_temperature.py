import pandas as pd
import numpy as np
import gc
import os
import xarray as xr
import time
import os

SEED = 100
np.random.seed(100)

start_time = time.perf_counter()


df_sqft = pd.read_csv('/scratch/hub3nm/Energy_Use_digital_twin/VA_sqft_solar_ensemble_model.csv') #This is the digital_twin with square footage
df_synthetic_base = pd.read_csv('/scratch/hub3nm/Energy_Use_digital_twin/virginia_synthetic_households_full_results.csv') #This is the EHP Digital twin
digital_twin = pd.merge(df_synthetic_base, df_sqft, on='hid',validate = 'one_to_one') #This adds square foot to the digital twin


assert len(digital_twin) == len(df_sqft), "length mismatch between sqft and digital_twin"

#Filter Analysis to Heat Pump Households
#digital_twin = digital_twin[digital_twin['heatpump_pred_final'] == 1].reset_index(drop=True) #This filters the digital twin to only include heat pump households

# ! remove the sample for the real run!

digital_twin['climate_key'] = digital_twin['hid'].copy()

print("Finished generating digital twin with square footage and heat pump households")


counter = 0

all_temperatures_2020 = pd.DataFrame()
folder_path = '/scratch/hub3nm/Energy_Use_digital_twin/NLDAS'
print(len(os.listdir(folder_path)))

for filename in os.listdir(folder_path):
    if filename.startswith('.'):
        continue
    file_path = os.path.join(folder_path, filename)
    data_set =xr.open_dataset(file_path, engine="netcdf4")
    temperature_C = data_set['Tair'] - 273.15
    temp_df = temperature_C.to_dataframe().reset_index()
    temp_df['time'] = pd.to_datetime(temp_df['time'], utc=True)
    temp_df['time_local'] = temp_df['time'].dt.tz_convert('America/New_York')
    all_temperatures_2020 = pd.concat([all_temperatures_2020, temp_df], ignore_index=True, axis = 0)
    counter += 1
    print(counter)
    
def rounder_lat (lat):
    return round((lat - 1/16) / (1/8)) * (1/8) + 1/16
digital_twin['lat_climate'] = digital_twin['residence_latitude_x'].apply(rounder_lat)
digital_twin['lon_climate'] = digital_twin['residence_longitude_x'].apply(rounder_lat)

output_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/temp_output_FULL'
os.makedirs(output_dir, exist_ok=True)

all_temperatures_2020.to_csv(os.path.join(output_dir, 'all_temperatures_2020.csv'))

all_temperatures_2020_unique = all_temperatures_2020['time_local'].drop_duplicates()


date_list = all_temperatures_2020_unique.tolist()

temp_by_date = dict(tuple(all_temperatures_2020.groupby('time_local')))

digital_twin = digital_twin.reset_index(drop=True)
digital_twin.to_parquet(os.path.join(output_dir, 'digital_twin_reference.parquet'), index=False)

# keep only what's needed for the join, to minimize memory per merge
dt_keys = digital_twin[['climate_key', 'lat_climate', 'lon_climate', 'fips']]


hours = (all_temperatures_2020[['time']].drop_duplicates()
         .sort_values('time').reset_index(drop=True))
hours['hour_index'] = hours.index
hours['time_local'] = hours['time'].dt.tz_convert('America/New_York')
hours['local_month'] = hours['time_local'].dt.month
hours['local_day']   = hours['time_local'].dt.day
hours['local_hour']  = hours['time_local'].dt.hour


hours = hours.sort_values(by = ['local_month', 'local_day', 'local_hour'])
hours.to_parquet(os.path.join(output_dir, 'hour_index.parquet'), index=False)

month_hour_df = hours[['local_month', 'local_day']]
month_hour_df = month_hour_df.drop_duplicates().copy()

fips_list = digital_twin['fips'].unique().to_list()








def create_weather_for_synthetic_dataset(row, fips):
    
    time_start = time.perf_counter()
    
    mth = row['local_month'] #Find month
    dy = row['local_day'] #Find Day
    dt_keys_here = dt_keys[dt_keys['fips'] == fips].copy() #What digital twin rows are in this FIPS Area
    
    time_list = hours[(hours['local_day'] == dy) & (hours['local_month'] == mth)].drop(columns = ['local_day', 'local_month'])
    
    temp_slice = temp_by_date[time_list['time_local'].tolist()]
    
    df_merged = pd.merge(dt_keys_here, temp_slice,
                             left_on=['lat_climate','lon_climate'],
                             right_on=['lat','lon'], how='left')
    df_merged.to_parquet(
        os.path.join(f'/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/temp_output_FULL/county_{fips}', f'temps_month{mth}day{dy}.parquet'),
        compression='snappy', index=False)
    
    time_end = time.perf_counter()
    
    print("This county has this many households ", len(dt_keys_here))
    print("This county took ", time_end - time_start, " seconds")
    
    del df_merged



print(len(fips_list), "Virginia has this many distinct codes FIPS")


for code in fips_list:
    os.makedirs(f'/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/temp_output_FULL/county_{code}', exist_ok = True)

"""
    for row in month_hour_df.itertuples():
        create_weather_for_synthetic_dataset(row, code)
    print("finished county ", code)
"""

from joblib import Parallel, delayed
import multiprocessing as mp
fork_context = mp.get_context("fork")

row_dict = {row.Index: row._asdict() for row in month_hour_df.itertuples()}


results = Parallel(n_jobs=-1, backend="loky", context=fork_context)(
    delayed(create_weather_for_synthetic_dataset)(row_dict[row.Index], code) 
    for row in month_hour_df.itertuples() 
    for code in fips_list
    gc.collect()
        
)


