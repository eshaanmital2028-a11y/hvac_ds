"""This script will add the SSP5 and SSP2 Scenarios to a base numpy array (n_hours x n_lat_values x n_lon_values).



"""
import numpy as np
import xarray as xr
import os
import pandas as pd
import polars as pl

REAL_SCENARIOS = ['ssp245', 'ssp585']
MIN_MAX = ['tasmin', 'tasmax']


#This python script will first unpack one file to see the underlying structure of nasa data.

def make_average_monthly_min_max(input_dir = None, output_dir = None):
    #___These are the filepaths for all the different models/scenarios/temp types
    input_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Weather_Scripts/NASA_DATA/WEATHER_NASA'
    output_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Weather_Scripts/NASA_DATA/AVERAGE_MONTHLY_MIN_MAX'
    os.mkdir(output_dir)
    weather_models = [file for file in os.listdir(input_dir) if 'download' not in file]

    scenarios = ['historical', 'ssp245','ssp585']
    min_max = ['tasmin', 'tasmax']
    #___This will be the loop for each weather model
    end_path = ''
    for weather_model in weather_models:
        end_path = os.path.join(input_dir, weather_model)
        os.mkdir(os.path.join(output_dir, weather_model))
        
        #___This will be the loop for each scenario
        for scenario in scenarios:
            os.mkdir(os.path.join(output_dir, weather_model, scenario))

            #___This will be the loop for min/max temperature
            for mm in min_max:
                os.mkdir(os.path.join(output_dir, weather_model, scenario, mm))
                list_of_years = [year for year in os.listdir(os.path.join(end_path, scenario, mm))]

                #___This will be the loop for days
                for year in list_of_years:
                    ds = xr.open_dataset(os.path.join(end_path, scenario, mm, year))
                    monthly_temp = ds[mm].groupby('time.month').mean(dim='time')
                    monthly_temp.to_netcdf(os.path.join(output_dir, weather_model, scenario, mm, year))
                    ds.close()
                    
    for weather_model in weather_models:
        for scenario in REAL_SCENARIOS:
            for mm in min_max:
                os.makedirs(os.path.join(output_dir, weather_model, scenario,  'average', mm), exist_ok = True)

                #Find the average between 2011 and 2030
                years_11_30 = []
                folder = os.path.join(output_dir, weather_model, scenario, mm)
                hist_folder = os.path.join(output_dir, weather_model, 'historical', mm)

                for year in range(2011, 2015):
                    input_path = [f for f in os.listdir(hist_folder) if str(year) in f][0]
                    years_11_30.append(xr.open_dataset(os.path.join(hist_folder, input_path)))
                for year in range(2015, 2031):
                    input_path = [f for f in os.listdir(os.path.join(output_dir, weather_model, scenario,mm )) if str(year) in f][0]
                    years_11_30.append(xr.open_dataset(os.path.join(folder, input_path)))
                    
                average_array_11_30 = xr.concat(years_11_30, dim="new_dim").mean(dim="new_dim")
                average_array_11_30.to_netcdf(os.path.join(output_dir, weather_model, scenario,  'average', mm, 'array_2011_2030.nc'))
                
                    
                #Find the average between 2041 and 2060
                years_41_60 = []
                for year in range(2041, 2061):
                    input_path = [f for f in os.listdir(folder) if str(year) in f][0]
                    years_41_60.append(xr.open_dataset(os.path.join(folder, input_path)))
                    
                average_array_41_60 = xr.concat(years_41_60, dim="new_dim").mean(dim="new_dim")
                average_array_41_60.to_netcdf(os.path.join(output_dir, weather_model, scenario,  'average', mm, 'array_2041_2060.nc'))
                
                average_difference = average_array_41_60 - average_array_11_30
                average_difference.to_netcdf(os.path.join(output_dir, weather_model, scenario, 'average', mm, 'average_difference.nc'))
                
                average_difference.close()
                average_array_41_60.close()
                average_array_11_30.close()

                
    #___Here we will average the min and max 

    for scenario in REAL_SCENARIOS:
        for mm in min_max:
            average_weather_models = []
            for weather_model in weather_models:
                average_weather_models.append(xr.open_dataset(os.path.join(output_dir, weather_model, scenario, 'average', mm, 'average_difference.nc')))
            average_across_weather_models = xr.concat(average_weather_models, dim = "newnew_dim").mean(dim = "newnew_dim")
            average_across_weather_models.to_netcdf(os.path.join(output_dir, f'{scenario}_{mm}_average_difference.nc'))

            

def load_delta(scenario, mm, lats, lons, da = None):
    """Monthly change in F on the NLDAS grid: (12, lat, lon)."""
    if da is None:
        da = xr.open_dataset(f'{AVG_DIR}/{scenario}_{mm}_average_difference.nc')[mm]
    
    if float(da['lon'].max()) > 180:
        lons = lons%360 #NASA lons may run 0-360
    da = da.sel(lat = lats, lon = lons, method = 'nearest', tolerance = 0.2)
    return da.transpose('month', 'lat', 'lon').values.astype('float32') * np.float32(1.8) 

AVG_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Weather_Scripts/NASA_DATA/AVERAGE_MONTHLY_MIN_MAX'
STATE_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Energy_Model_Complete/stateLevel'


def adjust_real_data(year: int) -> None:

    grid = np.load(f'{STATE_DIR}/nldas_hourly_F_{year}.npy', mmap_mode='r')
    axes = np.load(f'{STATE_DIR}/nldas_axes_{year}.npz')
    lats, lons = axes['lat'], axes['lon']
    dates = pd.DatetimeIndex(axes['time']).normalize()

    for scenario in REAL_SCENARIOS:
        d_min = load_delta(scenario, 'tasmin', lats, lons)
        d_max = load_delta(scenario, 'tasmax', lats, lons)
        out = np.lib.format.open_memmap(f'{STATE_DIR}/nldas_hourly_F_{year}_{scenario}.npy', mode = "w+", dtype = 'float32', shape=grid.shape)
        for day in dates.unique():
            hours = np.flatnonzero(dates == day)
            part = slice(hours[0], hours[-1] + 1)
            block = np.asarray(grid[part])
            t_min, t_max = block.min(axis = 0), block.max(axis = 0)
            rng = np.where(t_max > t_min, t_max - t_min, 1) #div by 0
            
            min_fraction = (block - t_min) / rng
            m = day.month - 1

            out[part] = block + min_fraction * d_max[m] + (1 - min_fraction) * d_min[m]
        out.flush()
        lost = int((np.isnan(out[0]) & ~np.isnan(grid[0])).sum())
        print(f'{scenario}: saved, {lost} land cells have no NASA value')

if __name__ == "__main__":
    make_average_monthly_min_max() 
    adjust_real_data(2020)