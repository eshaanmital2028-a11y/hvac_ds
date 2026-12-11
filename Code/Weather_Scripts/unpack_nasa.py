import pandas as pd
import numpy as np
import xarray as xr
import os
#This python script will first unpack one file to see the underlying structure of nasa data.





def main():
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
                    monthly_temp = ds[mm].sel(lat=slice(36.25, 39.75), lon=slice(276, 285)).groupby('time.month').mean(dim='time')
                    monthly_temp.to_netcdf(os.path.join(output_dir, weather_model, scenario, mm, year))
                    ds.close()
                    
    real_scenarios = ['ssp245', 'ssp585']
    for weather_model in weather_models:
        for scenario in real_scenarios:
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
    for scenario in real_scenarios:
        for mm in min_max:
            average_weather_models = []
            for weather_model in weather_models:
                average_weather_models.append(xr.open_dataset(os.path.join(output_dir, weather_model, scenario, 'average', mm, 'average_difference.nc')))
            average_across_weather_models = xr.concat(average_weather_models, dim = "newnew_dim").mean(dim = "newnew_dim")
            average_across_weather_models.to_netcdf(os.path.join(output_dir, f'{scenario}_{mm}_average_difference.nc'))
            
            
                
    
 
if __name__ == '__main__':
    main()
        
    