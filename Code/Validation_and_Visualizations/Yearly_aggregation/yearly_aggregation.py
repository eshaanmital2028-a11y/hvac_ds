import pandas as pd 
import os 
import numpy as np

relevant_cols = ['TOTAL_INPUT_W_ROT_Sum', 'Electric_Resistance_ROT_Sum', 'TOTAL_INPUT_W_PROPER_CALC_Sum', 'Electric_Resistance_PROPER_CALC_Sum']

def process_county(folder_path, county_path, scenario_label):
    path = os.path.join(folder_path, county_path)
    month_dfs = []
    
    for file in os.listdir(path):
        if file.endswith('.parquet'):  # Safety chk
            month_dfs.append(pd.read_parquet(os.path.join(path, file)))
            
    if not month_dfs:
        return pd.DataFrame()
        
    output = pd.concat(month_dfs)
    
    output_groupped = output.groupby('climate_key', as_index=False).agg({
        'TOTAL_INPUT_W_ROT_Sum': 'sum',
        'Electric_Resistance_ROT_Sum': 'sum',
        'TOTAL_INPUT_W_PROPER_CALC_Sum': 'sum',
        'Electric_Resistance_PROPER_CALC_Sum': 'sum'
    })
    
    output_groupped['Scenario'] = scenario_label
    
    return output_groupped

def main():
    # 1.Baseline Data
    county_dfs = []
    folder_path = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Aggregations/Monthly'
    for file in os.listdir(folder_path):
        county_dfs.append(process_county(folder_path, file, 'Historical'))
    final_df = pd.concat(county_dfs, ignore_index=True)
    
    # 2. SSP 245 Data
    county_dfs = []
    folder_path = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Aggregations/Monthly_ssp_245'
    for file in os.listdir(folder_path):
        county_dfs.append(process_county(folder_path, file, 'SSP_245'))
    final_df1 = pd.concat(county_dfs, ignore_index=True)
    
    # 3. SSP 585 Data
    county_dfs = []
    folder_path = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Aggregations/Monthly_ssp_585'
    for file in os.listdir(folder_path):
        county_dfs.append(process_county(folder_path, file, 'SSP_585'))
    final_df2 = pd.concat(county_dfs, ignore_index=True)
    
    final_df.to_csv('/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Yearly_aggregation/Yearly_HP_aggregated.csv', index=False)
    
    merged_df = final_df.merge(final_df1, on='climate_key', suffixes=('_Hist', '_ssp245')) \
                        .merge(final_df2, on='climate_key')
                        
    merged_df = merged_df.rename(columns={
        'TOTAL_INPUT_W_ROT_Sum': 'TOTAL_INPUT_W_ROT_Sum_ssp585',
        'Electric_Resistance_ROT_Sum': 'Electric_Resistance_ROT_Sum_ssp585',
        'TOTAL_INPUT_W_PROPER_CALC_Sum': 'TOTAL_INPUT_W_PROPER_CALC_Sum_ssp585',
        'Electric_Resistance_PROPER_CALC_Sum': 'Electric_Resistance_PROPER_CALC_Sum_ssp585',
        'Scenario': 'Scenario_ssp585'
    })
    
    merged_df.to_csv('/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Yearly_aggregation/Yearly_HP_aggregated_climate_extended.csv', index=False)

if __name__ == "__main__":
    main()
