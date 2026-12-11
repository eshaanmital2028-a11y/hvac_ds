import numpy as np
import pandas as pd
import os
from joblib import Parallel, delayed


input_dir_path = '/project/bii_nssac/EnergyModelling/nssac/outputData'
folder_format_day = '2019_01_01'
output_path = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Swapna_results'
#file_structure is input_dir_path -> day -> state fip -> county_fip csvs

# hvac columns are structure like f'hvac_kwh_{hour}'

#We will extract 24 hour profiles and then stack them



try:
    cpu_count = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
except ValueError:
    cpu_count = 1


def main():
    """Process all days"""
    list_of_days = [
        day for day in os.listdir(input_dir_path)
        if os.path.isdir(os.path.join(input_dir_path, day))
    ]

    relevant_columns = [
        f'hvac_kwh_{hr}' for hr in range(1, 25)
    ]
    relevant_columns.extend(['hid', 'sqft', 'hasElectricHeat', 'hasAC'])

    results = Parallel(n_jobs=cpu_count)(
        delayed(process_day)(day, relevant_columns)
        for day in list_of_days
    )

    results = [df for df in results if not df.empty]

    if not results:
        print("No data found. No output file written.", flush=True)
        return

    os.makedirs(output_path, exist_ok=True)

    output_file = os.path.join(output_path, 'swapna_files.csv')

    pd.concat(results, ignore_index=True).to_csv(
        output_file, index=False
    )

    print(f"saved the results to {output_file}", flush=True)



def process_day(day_path, relevant_columns):
    path = os.path.join(input_dir_path, day_path)
    state_path = os.path.join(path, '51', 'output')

    if not os.path.isdir(state_path):
        print(f"Skipping {day_path}: no 51/output directory", flush=True)
        return pd.DataFrame()

    day_dfs = []

    for county_file in os.listdir(state_path):
        # Process only csv files
        if not county_file.endswith('.csv'):
            continue

        df = process_county(state_path, county_file, relevant_columns)

        if not df.empty:
            day_dfs.append(df)

    print(f"processed {day_path}: {len(day_dfs)}  counties",
          flush=True)

    if not day_dfs:
        return pd.DataFrame()

    return pd.concat(day_dfs, ignore_index=True)


def process_county(path, county_file, relevant_columns):
    """Process one county csv for a given day."""
    path_full = os.path.join(path, county_file)

    try:
        ret = pd.read_csv(path_full, usecols=relevant_columns)
        return ret[(ret['hasElectricHeat'] == 1) & (ret['hasAC'] == 1)]
    except ValueError as e:
        print(f"Skipping {path_full}: {e}", flush=True)
        return pd.DataFrame()
    
if __name__ == "__main__":
    main()
    
