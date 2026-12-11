import os 
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import re
from concurrent.futures import ProcessPoolExecutor

cpu_count  =  int(os.environ.get('SLURM_CPUS_PER_TASK', 1))

output_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Aggregations/Daily_load_profiles'
input_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/EnergyConsumption_parquet'

#Inside input dir, each file has format 'county_{fips}' and then is organized by day

#Inside output_dir thsi will save each file as a parquet, one for rot, and one for proper calc

rot_output_file = 'rot_daily_load_profiles.parquet'
proper_calc_output_file = 'proper_calc_daily_load_profiles.parquet'


#'AVG_TOTAL_INPUT_W_PROPER_CALC_UTC_TIME_2020-01-01 00:00:00+00:00_NY_TIME_2019-12-31 19:00:00-05:00'

# The two types of columns we want to extract from each file are 
ROT_column_filter = 'AVG_TOTAL_INPUT_W_ROT_UTC_TIME_2020'
Proper_calc_column_filter = 'AVG_TOTAL_INPUT_W_PROPER_CALC_UTC_TIME_2020'

#Make sure to filter to not use the last day of 2019, last day of 2020 since they aren't complete days in EST

def change_column_names(col_name):
    if 'AVG' in col_name:
        m = re.search(r'UTC_TIME_\d{4}-\d{2}-\d{2}\s(\d{2})', col_name)
        if m:
            return f'hour_{(int(m.group(1)) - 5) % 24}'   # EST hour from UTC
    return col_name
    

def process_day(county_filename, day_filename, method):
    """This will return a dataframe"""
    other_useful_columns = 'climate_key'
    schema = pq.read_schema(os.path.join(input_dir, county_filename, day_filename))
    columns = schema.names
    
    if method == 'rot':
        rot_columns = [col for col in columns if ROT_column_filter in col]
        rot_columns.append(other_useful_columns)
        output_df = pd.read_parquet(os.path.join(input_dir, county_filename, day_filename), columns = rot_columns)
        output_df.rename(columns = change_column_names, inplace= True)
        hour_cols = [col for col in output_df.columns if col.startswith('hour_')]
        output_df[hour_cols] = output_df[hour_cols].round(3).astype(np.float32)

        return output_df
        
    if method == 'proper_calc':
        proper_calc_columns = [col for col in columns if Proper_calc_column_filter in col]
        proper_calc_columns.append(other_useful_columns)
        output_df = pd.read_parquet(os.path.join(input_dir, county_filename, day_filename), columns = proper_calc_columns)
        output_df.rename(columns = change_column_names, inplace= True)
        hour_cols = [col for col in output_df.columns if col.startswith('hour_')]
        output_df[hour_cols] = output_df[hour_cols].round(3).astype(np.float32)

        return output_df
        


        
    
    
def process_county(county_filename):
    """This will return two dataframes"""
    file_we_want = os.path.join(input_dir, county_filename)
    
    county_files_rot = []
    county_files_proper_calc = []
    
    for file in os.listdir(file_we_want):
        if '2019' in file or 'year2020_month12_day31' in file: #These aren't full days, so it will mess it up
            continue
        else: 
            county_files_rot.append(process_day(county_filename, file, 'rot'))
            county_files_proper_calc.append(process_day(county_filename, file, 'proper_calc'))
    
    return pd.concat(county_files_rot, axis =0, ignore_index = True), pd.concat(county_files_proper_calc, axis = 0, ignore_index = True)
    
    
    
    
def main():
    
    counties = os.listdir(input_dir)

    list_of_dataframes_rot = [] #make a list and then concat at the end bcs it is cheaper
    list_of_dataframes_proper_calc = []
    
    with ProcessPoolExecutor(max_workers=cpu_count) as executor:
        results = executor.map(process_county, counties)
        for df_rot, df_proper_calc in results:
            if not df_rot.empty:
                list_of_dataframes_rot.append(df_rot)
                list_of_dataframes_proper_calc.append(df_proper_calc)


    pd.concat(list_of_dataframes_rot, axis = 0, ignore_index = True).to_parquet(os.path.join(output_dir, rot_output_file), index = False)
    pd.concat(list_of_dataframes_proper_calc, axis = 0, ignore_index = True).to_parquet(os.path.join(output_dir, proper_calc_output_file), index = False)


if __name__ == '__main__':
    main()



