
import pandas as pd
import numpy as np
import os
#NHSLDMEM
#SQFTRANGE
#INCOME


def main():
    output_path = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Comparison_with_RECS/recs_binning.csv'
    recs_path = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/recs2020_public_v7.csv'
    columns_we_want = ['NHSLDMEM', 'SQFTRANGE', 'MONEYPY']
    
    recs = pd.read_csv(recs_path)
    recs_va = recs[recs['STATE_FIPS'] == 51] 
    recs_va['TOTAL_KWH_HVAC'] = recs_va['KWHSPH'] + recs_va['KWHCOL']
    recs_va_hp = recs_va[(recs_va['EQUIPM'] == 4) | (recs_va['EQUIPM'] == 13)]
    
    output_dfs = []
    
    for col in columns_we_want:
        
        df = recs_va_hp.groupby(col, as_index=False)['TOTAL_KWH_HVAC'].agg(
                mean='mean', 
                count='count')

        df = df.rename(columns={col: 'bin_value'})
        df['demographic_category'] = col
        output_dfs.append(df)
        

    final_df = pd.concat(output_dfs)
    final_df = final_df[['demographic_category', 'bin_value', 'mean', 'count']]
    final_df.to_csv(output_path, index = False)
    
    
main()