import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

plt.rc('font', size=15)

input_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Aggregations/Daily_load_profiles' 
output_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/intermediate_results'

proper_calc_file = 'proper_calc_daily_load_profiles.parquet'
rot_file = 'rot_daily_load_profiles.parquet'

hour_cols = [f'hour_{i}' for i in range(24)]

proper_calc_df = pd.read_parquet(os.path.join(input_dir, proper_calc_file), columns = hour_cols)
proper_calc_df = proper_calc_df.round(2)
rot_df = pd.read_parquet(os.path.join(input_dir, rot_file), columns = hour_cols)
rot_df = rot_df.round(2)

average_24_hour_profile_proper_calc_df = proper_calc_df.mean(axis = 0)
average_24_hour_profile_rot_df = rot_df.mean(axis = 0)
print(average_24_hour_profile_proper_calc_df)
print(average_24_hour_profile_rot_df)
for name, df in [
    ("Proper calc", proper_calc_df),
    ("Rule of thumb", rot_df),
]:
    hourly_means = df.mean(axis=0)

    print(f"\n{name}")
    print("Rows:", len(df))
    print("Mean across hours:", hourly_means.mean())
    print("Maximum hourly mean:", hourly_means.max())
    print("Maximum individual value:", df.max().max())




plt.figure(figsize = (10,6))
sns.lineplot(data = average_24_hour_profile_proper_calc_df, label = "1st Percentile Design Temperature")
sns.lineplot(data = average_24_hour_profile_rot_df, label = "Rule of Thumb")
plt.xticks(range(24), [label.replace('hour_', '') for label in hour_cols])
plt.title("24-Hour Load Profile by Heat Pump Sizing Mechanism")
plt.xlabel("Hour")
plt.ylabel("Watts")
plt.savefig(os.path.join(output_dir, 'heatpump_sizing_comparison.png'), dpi = 300)
"""

#Heatpump vs nonheatpump comparison


import pyarrow.parquet as pq

hour_cols = [f'hour_{i}' for i in range(24)]

def get_average_profile(file_path, columns):
    #Calculates the column means of a Parquet file chunk by chunk to save memory.
    parquet_file = pq.ParquetFile(file_path)
    
    running_sum = pd.Series(0.0, index=columns)
    total_rows = 0
    
    for i in range(parquet_file.num_row_groups):
        chunk = parquet_file.read_row_group(i, columns=columns).to_pandas()
        running_sum += chunk.sum(axis=0)
        total_rows += len(chunk)
        
    if total_rows > 0:
        return (running_sum / total_rows).round(2)
    return running_sum

proper_calc_file = 'proper_calc_heating_profiles.parquet'
er_file = 'er_nonheatpump_heating_profiles.parquet'
hour_cols = [f'hour_{i}' for i in range(24)]

# File pathsss
proper_calc_path = os.path.join(input_dir, proper_calc_file)
er_path = os.path.join(input_dir, er_file)

# Compute averages without full memory load
average_24_hour_profile_proper_calc_df = get_average_profile(proper_calc_path, hour_cols)
average_24_hour_profile_nhp_df = get_average_profile(er_path, hour_cols)


plt.figure(figsize = (12,6))
plt.rc('font', size=16)

sns.lineplot(data = average_24_hour_profile_proper_calc_df, label = "EHP")
sns.lineplot(data = average_24_hour_profile_nhp_df, label = "Only Electric Resistance")
plt.xticks(range(24), [label.replace('hour_', '') for label in hour_cols])
plt.title("24-Hour Heating Profile of EHP and Electric Resistance-Only Households")
plt.xlabel("Hour")
plt.ylabel("Watts")
plt.savefig(os.path.join(output_dir, 'heatpump_vs_nhp.png'), dpi = 300)
"""