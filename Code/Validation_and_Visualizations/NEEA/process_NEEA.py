import pandas as pd
import os
import numpy as np


NEEA_folder = '/project/bii_nssac/EnergyModelling/HeatPump/NEEA'

points = pd.read_csv(os.path.join(NEEA_folder, 	'POINTS v9.2.csv'))
points = points[(points['circuit_label'].str.contains('heat pump', case = False, na =False)) |  (points['circuit_label'].str.contains('Heatpump', case = False, na = False))]
points = points[~points['circuit_label_type_desc'].str.contains('water', case = False, na= False)] #filter out water heat pumps
print(f"Sample size {points['ee_site_id'].nunique()}")
wide_df = pd.read_csv(os.path.join(NEEA_folder, 'POWER60_WIDE.csv'))
wide_df = wide_df[wide_df['EE_SITE_ID'].isin(points['ee_site_id'])]



groups = {
    'HP':      ('Ducted Heatpump_', 'Ductless Heatpump_'),
    'Backup':  ('Electric Furnace_', 'Electric Baseboard Heaters_', 'Other Zonal Heat_', 'PTAC'),
    'Cooling': ('Central AC_', 'Room AC'),
    'GasFurn': ('Gas Furnace (Component)_',),
    'Mains':   ('Mains_', 'Mains With Solar'),
}

header = wide_df.columns
cols = {g: [c for c in header if c.startswith(p)] for g, p in groups.items()}


for g, c in cols.items():
    wide_df[g] = wide_df[c].sum(axis=1, min_count=1)  

wide_df['HVAC_kWh'] = wide_df[['HP', 'Backup', 'Cooling']].sum(axis=1, min_count=1)

#HVAC_kWh
#MIN_T_l
#EE_SITE_ID





wide_df['MIN_T_l'] = pd.to_datetime(wide_df['MIN_T_l'], format = '%Y-%m-%d %H:%M:%S.%f')
wide_df['Date'] = wide_df['MIN_T_l'].dt.date
wide_df['Hour'] = wide_df['MIN_T_l'].dt.hour



wide_df['Date'] = wide_df['MIN_T_l'].dt.date
n = wide_df.groupby(['EE_SITE_ID', 'Date']).size()
print(n.value_counts())   #

wide_df['Hour'] = 'hour_' + wide_df['Hour'].astype(str)
pivoted_wide_df = wide_df.pivot(index = ['Date', 'EE_SITE_ID'], columns = 'Hour', values = 'HVAC_kWh')
final_df = pivoted_wide_df.reset_index()

final_df.to_csv('/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/NEEA_hourly_data_pivoted.csv', index =False)
