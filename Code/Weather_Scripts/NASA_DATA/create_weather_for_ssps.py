import pandas as pd
import numpy as np
import os
import xarray as xr
import datetime
#	ssp245_tasmax_average_difference.nc
# This program will add the adjusted temperature data for two climate scenarios, "SSP5 - 8.5" and SSP 2 - 4.5. This will be added to 2020 NLDAS data.

def main():
    methods = ['ssp585', 'ssp245']
    min_max = ['tasmin', 'tasmax']
    INPUT_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/temp_output_FULL'
    INPUT_DIR_1 = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP'
    INPUT_DIR_CLIMATE = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Weather_Scripts/NASA_DATA/AVERAGE_MONTHLY_MIN_MAX'
    columns_tair_deltas = ['Delta_Tair_Max_SSP585', 'Delta_Tair_Min_SSP585', 'Delta_Tair_Min_SSP245','Delta_Tair_Max_SSP245' ]
    string_other = '_average_difference.nc'
    ssp585_tasmin=xr.open_dataset(os.path.join(INPUT_DIR_CLIMATE, 'ssp585_tasmin' + string_other))
    ssp585_tasmax=xr.open_dataset(os.path.join(INPUT_DIR_CLIMATE, 'ssp585_tasmax' + string_other))
    ssp245_tasmin=xr.open_dataset(os.path.join(INPUT_DIR_CLIMATE, 'ssp245_tasmin' + string_other))
    ssp245_tasmax=xr.open_dataset(os.path.join(INPUT_DIR_CLIMATE, 'ssp245_tasmax' + string_other))
    
    OUTPUT_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/temp_output_climate_scenarios_FULL'
    
    for county in os.listdir(INPUT_DIR):
        if 'county' not in county:
            continue
        os.makedirs(os.path.join(OUTPUT_DIR, county), exist_ok = True)
        
        
        for day_file in os.listdir(os.path.join(INPUT_DIR, county)):
            df = pd.read_parquet(os.path.join(INPUT_DIR, county, day_file))
            df['Tair_min'] = df.groupby('climate_key')['Tair'].transform('min')
            df['Tair_max'] = df.groupby('climate_key')['Tair'].transform('max')
            df['Tair_difference'] = df['Tair_max'] - df['Tair_min']
            df["Tair_difference"] = df["Tair_difference"].replace(0, np.nan)

            step = 0.25
            offset = 0.125
            df['NASA_lat'] = np.round((df['lat'] - offset)/step) * step + offset
            df['NASA_long'] = np.round((df['lon'] - offset)/step) * step + offset
            df['est_col'] = pd.to_datetime(df['time']) - pd.Timedelta(hours=5)
            df['month']= df['est_col'].dt.month
            
            lat_coord = xr.DataArray(df["NASA_lat"], dims="z")
            lon_coord = xr.DataArray(df["NASA_long"], dims="z")
            month_coord = xr.DataArray(df["month"], dims="z")
            
            extracted_values = ssp585_tasmin['tasmin'].sel(
                lat=lat_coord, lon=lon_coord, month=month_coord, method="nearest" 
            ).values
            df['Delta_Tair_Min_SSP585'] = extracted_values
            
            extracted_values = ssp585_tasmax['tasmax'].sel(
                lat=lat_coord, lon=lon_coord, month=month_coord, method="nearest" 
            ).values
            df['Delta_Tair_Max_SSP585'] = extracted_values
            
            
            extracted_values = ssp245_tasmin['tasmin'].sel(
                lat=lat_coord, lon=lon_coord, month=month_coord, method="nearest" 
            ).values
            df['Delta_Tair_Min_SSP245'] = extracted_values
            
            
            extracted_values = ssp245_tasmax['tasmax'].sel(
                lat=lat_coord, lon=lon_coord, month=month_coord, method="nearest" 
            ).values
            df['Delta_Tair_Max_SSP245'] = extracted_values
            
            
            df['Tair_SSP245'] = df['Tair'] + (df['Delta_Tair_Min_SSP245'] * ((df['Tair'] - df['Tair_min']) / (df['Tair_difference']))) + (df['Delta_Tair_Max_SSP245'] * ((df['Tair_max'] - df['Tair']) / (df['Tair_difference'])))
            df['Tair_SSP585'] = df['Tair'] + (df['Delta_Tair_Min_SSP585'] * ((df['Tair'] - df['Tair_min']) / (df['Tair_difference']))) + (df['Delta_Tair_Max_SSP585'] * ((df['Tair_max'] - df['Tair']) / (df['Tair_difference'])))
            df.to_parquet(os.path.join(OUTPUT_DIR, county, day_file))


if __name__ == "__main__":
    main()