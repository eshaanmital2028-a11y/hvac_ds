import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor

def process_day_file(file_path):
    try:
        parquet_file = pq.ParquetFile(file_path)
        df = parquet_file.read().to_pandas()
        column_names = parquet_file.metadata.schema.names
        
        average_input_w_columns = [col for col in column_names if 'AVG' in col and 'TOTAL_INPUT_W' in col]
        outdoor_temp_columns = [col for col in column_names if 'Tair' in col]
        indoor_temp_columns = [col for col in column_names if 'indoor_temp' in col]
        
        for col in average_input_w_columns:
            result = col.split("UTC")[-1]
            
            tair_matches = [x for x in outdoor_temp_columns if result in x]
            indoor_matches = [x for x in indoor_temp_columns if result in x]
            
            if not tair_matches or not indoor_matches:
                continue
                
            tair_col = tair_matches[0]
            indoor_temp_col = indoor_matches[0]
            
            df["Heating_" + result] = np.where(df[tair_col] < df[indoor_temp_col], df[col], 0)

        df.to_parquet(file_path, index=False)
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
import sys

if __name__ == "__main__":
    num = sys.argv[1]

    input_dir = f'/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/EnergyConsumption_parquet_ssp_{num}'
    if num == '3':
        input_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/EnergyConsumption_parquet'
    
    
    all_files = []
    counties = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]
    
    for county in counties:
        county_path = os.path.join(input_dir, county)
        for file in os.listdir(county_path):
            if file.endswith('.parquet') and not file.startswith('.'):
                all_files.append(os.path.join(county_path, file))
                
    max_workers = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
    print(f"Running pool with {max_workers} workers processing {len(all_files)} total files.")
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        executor.map(process_day_file, all_files)
