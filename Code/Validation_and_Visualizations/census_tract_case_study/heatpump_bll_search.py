import pandas as pd
import numpy as np


import os

input_dir = '/project/bii_nssac/EnergyModelling/HeatPump/'
file1 = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/virginia_synthetic_households_full_results.csv'
file2= 	'/project/bii_nssac/EnergyModelling/HeatPump/original_synthetic_population.csv'

df1 = pd.read_csv( file1)
df2 = pd.read_csv(file2)

merged = pd.merge(df1, df2, on = 'hid', how = 'inner')

albemarle = merged[merged['admin2_x'] == 3]
print("Albemarle has this many ER households: ", len(albemarle[(albemarle['FUELHEAT'] == 5) & (albemarle['heatpump_pred_final'] == 0)]))

lmi = merged[ merged['hh_income']< 100000 ]
print("proportion of low income w/ electric resistance", 1/(len(lmi) / len(lmi[(lmi['FUELHEAT'] == 5) & (lmi['heatpump_pred_final'] == 0)])))
