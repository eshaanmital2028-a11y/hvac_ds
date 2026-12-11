import pandas as pd
import numpy as np
import gc
from sklearn.metrics.pairwise import Parallel
import os
import xarray as xr
import time
from joblib import Parallel, delayed
import multiprocessing as mp
import os
import xgboost
import re
import os
import datetime
from zoneinfo import ZoneInfo


#Script start time
start_time = time.perf_counter() 

#Set the seed for all models to a constant
SEED = 100
np.random.seed(100)
job_count = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

#Import RECS 2020
recs_file = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/recs2020_public_v7.csv'
recs_df = pd.read_csv(recs_file)
recs_df_virginia = recs_df[recs_df['STATE_FIPS'] == 51].copy() #This filters RECS 2020 to Virginia

window_mapping = {
    1: 1,
    2: 3,
    3: 6,
    4: 10,
    5: 16,
    6: 20,
    7: 30,
} #This bottom codes windows

recs_df_virginia['WINDOWS'] = recs_df_virginia['WINDOWS'].map(window_mapping)
# draw a width and height per household, not one scalar for the whole column

_n_va = len(recs_df_virginia)

recs_df_virginia['total_window_feet'] = (
    recs_df_virginia['WINDOWS']
    * np.random.uniform(24, 48, size=_n_va)
    * np.random.uniform(36, 72, size=_n_va)
    / 144
) #This estimates the amount of windows for each household in square feet


recs_df_virginia['TOTAL_WALL_AREA'] =  4 * np.sqrt(recs_df_virginia['SQFTEST']) * 8 #This estimates total wall area for each household
recs_df_virginia['WINDOW_TO_WALL'] = recs_df_virginia['total_window_feet'] / recs_df_virginia['TOTAL_WALL_AREA'] #Ratio of window area to wall area
window_std = recs_df_virginia['WINDOW_TO_WALL'].std() #This gives us the distribution of window to wall
window_mean = recs_df_virginia['WINDOW_TO_WALL'].mean() #This gives us the average window to wall ratio
print("Window to wall mapping is complete", flush = True)



#Add SQFT Digital Twin and Normal Digital Twin

df_sqft = pd.read_csv('/scratch/hub3nm/Energy_Use_digital_twin/VA_sqft_solar_ensemble_model.csv') #This is the digital_twin with square footage
df_synthetic_base = pd.read_csv('/scratch/hub3nm/Energy_Use_digital_twin/virginia_synthetic_households_full_results.csv') #This is the EHP Digital twin
digital_twin = pd.merge(df_synthetic_base, df_sqft, on='hid',validate = 'one_to_one') #This adds square foot to the digital twin
assert len(digital_twin) == len(df_sqft), "length mismatch between sqft and digital_twin"

print("SQFT Digital Twin Merged with Digital Twin", flush = True)

#Filter Analysis to Heat Pump Households
digital_twin = digital_twin[digital_twin['heatpump_pred_final'] == 1].reset_index(drop=True) #This filters the digital twin to only include heat pump households

digital_twin['climate_key'] = digital_twin['hid'].copy()
print("Finished filtering digital twin and adding climate_key")

output_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/EnergyConsumption'
os.makedirs(output_dir, exist_ok=True)



#=========== Everything below this is for finding 1st percentile design temperature ========
def rounder_lat (lat):
    return round((lat - 1/16) / (1/8)) * (1/8) + 1/16


#!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!#!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!#!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!#!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
#digital_twin = digital_twin[digital_twin['fips'] == 51001]

digital_twin['lat_climate'] = digital_twin['residence_latitude_x'].apply(rounder_lat)
digital_twin['lon_climate'] = digital_twin['residence_longitude_x'].apply(rounder_lat)


counter = 0
all_temperatures_2020 = pd.DataFrame()
folder_path = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/NLDAS'
print(len(os.listdir(folder_path)))

for filename in os.listdir(folder_path):
    if filename.startswith('.'):
        continue
    file_path = os.path.join(folder_path, filename)
    data_set =xr.open_dataset(file_path, engine="netcdf4")
    data_set['temperature_F'] = (data_set['Tair'] - 273.15) * 9/5 + 32 #Converting kelvins to F
    temp_df = data_set['temperature_F'].to_dataframe().reset_index()
    all_temperatures_2020 = pd.concat([all_temperatures_2020, temp_df], ignore_index=True, axis = 0)
    counter += 1
    print(counter)

#NLDAS masks cells outside its land domain; an all-NaN cell has no design condition to find
_n_hourly = len(all_temperatures_2020)
all_temperatures_2020 = all_temperatures_2020.dropna(subset=['temperature_F'])
print(f"dropped {_n_hourly - len(all_temperatures_2020)} masked hourly rows, {len(all_temperatures_2020)} remain")

#One row per grid cell, so joining this onto the twin can't multiply households by 8,784 hours
climate_by_cell = (
    all_temperatures_2020.groupby(['lat', 'lon'])['temperature_F'] #We want the first percentile air temp 
    .quantile(0.01)
    .rename('lowest_temp_ninety_nine_percentile')
    .reset_index()
)

design_temp_by_row = (
    all_temperatures_2020.groupby(['lat', 'lon'])['temperature_F']
    .transform(lambda s: s.quantile(0.01))
)
offset_from_design = (all_temperatures_2020['temperature_F'] - design_temp_by_row).abs()

idx = offset_from_design.groupby(
    [all_temperatures_2020['lat'], all_temperatures_2020['lon']]
).idxmin()

design_hour = (all_temperatures_2020.loc[idx, ['lat','lon','time']]
           .rename(columns={'time':'lowest_temp_utc'})) #timestamp of the design hour

design_hour['lowest_temp_mo_dy_hr'] = (
    pd.to_datetime(design_hour['lowest_temp_utc'], utc=True).dt.tz_convert('America/New_York'))

climate_by_cell = climate_by_cell.merge(design_hour, on=['lat','lon'], how='left')

assert not climate_by_cell.duplicated(['lat', 'lon']).any()

print(len(digital_twin))

digital_twin['TEMPGONE'] = np.random.normal(loc = recs_df_virginia[recs_df_virginia['TEMPGONE'] > -2]['TEMPGONE'].mean(), scale = recs_df_virginia[recs_df_virginia['TEMPGONE'] > -2]['TEMPGONE'].std(), size = len(digital_twin))
digital_twin['TEMPHOME'] = np.random.normal(loc = recs_df_virginia[recs_df_virginia['TEMPHOME'] > -2]['TEMPHOME'].mean(), scale = recs_df_virginia[recs_df_virginia['TEMPHOME'] > -2]['TEMPHOME'].std(), size = len(digital_twin))
digital_twin['TEMPNITE'] = np.random.normal(loc = recs_df_virginia[recs_df_virginia['TEMPNITE'] > -2]['TEMPNITE'].mean(), scale = recs_df_virginia[recs_df_virginia['TEMPNITE'] > -2]['TEMPNITE'].std(), size = len(digital_twin))

digital_twin['TEMPHOMEAC'] = np.random.normal(loc = recs_df_virginia[recs_df_virginia['TEMPHOMEAC'] > -2]['TEMPHOMEAC'].mean(), scale = recs_df_virginia[recs_df_virginia['TEMPHOMEAC'] > -2]['TEMPHOMEAC'].std(), size = len(digital_twin))
digital_twin['TEMPGONEAC'] = np.random.normal(loc = recs_df_virginia[recs_df_virginia['TEMPGONEAC'] > -2]['TEMPGONEAC'].mean(), scale = recs_df_virginia[recs_df_virginia['TEMPGONEAC'] > -2]['TEMPGONEAC'].std(), size = len(digital_twin))
digital_twin['TEMPNITEAC'] = np.random.normal(loc = recs_df_virginia[recs_df_virginia['TEMPNITEAC'] > -2]['TEMPNITEAC'].mean(), scale = recs_df_virginia[recs_df_virginia['TEMPNITEAC'] > -2]['TEMPNITEAC'].std(), size = len(digital_twin))

digital_twin = pd.merge(digital_twin, climate_by_cell, left_on=['lat_climate', 'lon_climate'], right_on=['lat', 'lon'], how='left', validate='many_to_one')

assert digital_twin['lowest_temp_mo_dy_hr'].notna().all(), (
    f"{digital_twin['lowest_temp_mo_dy_hr'].isna().sum()} households rounded onto a grid cell with no temperature data"
)


time_use_df = pd.read_csv('/scratch/hub3nm/Energy_Use_digital_twin/houseOccupancy_VA_aggregated.csv')
time_use_df['hid'] = time_use_df['HID']
digital_twin = digital_twin.merge(time_use_df, on = 'hid', how = 'left', validate = 'one_to_one')


def find_indoor(row):
    stamp = pd.Timestamp(row['lowest_temp_mo_dy_hr'])

    month = stamp.month
    hour = stamp.hour
    period_season = ''
    period_day = ''
    hour_string = f"t{hour}"

    at_home = False

    if row[hour_string] > 0:
        at_home = True

    if month in [10, 11, 12, 1, 2, 3]:
        period_season = ''
    elif month in [4, 5, 6, 7, 8, 9]:
        period_season = 'AC'
    if hour in range(23, 24) or hour in range(0, 7):
        period_day = 'NITE'

    elif at_home:
        period_day = 'HOME'
    elif not at_home:
        period_day = 'GONE'
    period = f"TEMP{period_day}{period_season}"
    return row[period]




digital_twin['indoor_temp_at_ninety_nine_percentile'] = digital_twin.apply(lambda row: find_indoor(row), axis =1)

print("Finished generating temperature columns")

digital_twin['ROOF_AREA'] = 1.5 * digital_twin['SQFT'] #We estimate roof area

digital_twin['TOTAL_WALL_AREA'] =  4 * np.sqrt(digital_twin['SQFT']) * 8 #Estimate of wall area
digital_twin['WINDOW_TO_WALL'] = np.random.normal(loc = window_mean, scale = window_std, size=digital_twin.shape[0]).clip(0.001, 0.5)
digital_twin['total_window_feet'] = digital_twin['WINDOW_TO_WALL'] * digital_twin['TOTAL_WALL_AREA']
digital_twin['TOTAL_WALL_AREA_MINUS_WINDOWS'] = digital_twin['TOTAL_WALL_AREA'] - digital_twin['total_window_feet']

wall_insulation_df = pd.DataFrame({
    'Dependency=Location Region': ['CR08', 'CR08', 'CR08', 'CR08', 'CR08', 'CR08', 'CR08', 'CR08', 'CR08', 'CR08'],
    'Dependency=Vintage': [1, 2, 3, 4, 5, 6, 7, 1, 8, 9],
    'Dependency=Geometry Wall Type': ['Wood Frame'] * 10,
    'Option=Wood Stud, Uninsulated, R-3': [1, 1, 1, 0.5, 0.02, 0, 0, 1, 0, 0],
    'Option=Wood Stud, R-7': [0, 0, 0, 0.5, 0, 0, 0, 0, 0, 0],
    'Option=Wood Stud, R-11': [0, 0, 0, 0, 0.84, 0.57, 0.6, 0, 0.6, 0.6],
    'Option=Wood Stud, R-15': [0, 0, 0, 0, 0, 0.31, 0.22, 0, 0.22, 0.22],
    'Option=Wood Stud, R-19': [0, 0, 0, 0, 0.14, 0.12, 0.18, 0, 0.18, 0.18]
})

option_cols = [
    col for col in wall_insulation_df.columns
    if col.startswith('Option=')
]

def sample_wall_insulation(vintage):
    row = wall_insulation_df[
        wall_insulation_df['Dependency=Vintage'] == vintage
    ].iloc[0]

    probabilities = row[option_cols].astype(float).values

    return np.random.choice(
        option_cols,
        p=probabilities,
    )

digital_twin['WALL_INSULATION'] = (
    digital_twin['YEARMADERANGE']
    .apply(sample_wall_insulation)
)

print(digital_twin['WALL_INSULATION'].values)

wall_insulation_mapping = {
    'Option=Wood Stud, Uninsulated, R-3': 3,
    'Option=Wood Stud, R-7': 7,
    'Option=Wood Stud, R-11': 11,
    'Option=Wood Stud, R-15': 15,
    'Option=Wood Stud, R-19': 19
}
digital_twin['WALL_INSULATION_R'] = digital_twin['WALL_INSULATION'].map(wall_insulation_mapping)



roof_insulation_df = pd.read_csv('/scratch/hub3nm//Energy_Use_digital_twin/aggregated_ceiling_file.csv')

roof_option_cols = [
     col for col in roof_insulation_df.columns
     if col.startswith('R-') or col.startswith('Uninsulated')
]

def sample_roof_insulation(vintage):
    row = roof_insulation_df[
        roof_insulation_df['Dependency=Vintage'] == vintage
    ].iloc[0]

    probabilities = row[roof_option_cols].astype(float).values

    return np.random.choice(
        roof_option_cols,
        p=probabilities,
    )

digital_twin['YEARMADERANGE_ROOF'] = digital_twin['YEARMADERANGE'].clip(1, 8)

digital_twin['ROOF_INSULATION_R'] = (
    digital_twin['YEARMADERANGE_ROOF']
    .apply(sample_roof_insulation)
)

roof_insulation_mapping = {
    'R-7': 7,
    'R-13': 13,
    'R-19': 19,
    'R-30': 30,
    'R-38': 38,
    'R-49': 49,
    'Uninsulated': 2
}
digital_twin['ROOF_INSULATION_R'] = digital_twin['ROOF_INSULATION_R'].map(roof_insulation_mapping)

print("Finished generating insulation columns")






features = ['TYPEHUQ', 'KOWNRENT','YEARMADERANGE','BEDROOMS',
            'MONEYPY','NHSLDMEM', 'UATYP10',
            'HDD30YR_PUB','CDD30YR_PUB','HOUSEHOLDER_RACE','FUELHEAT']


categorical_features = ['TYPEHUQ', 'KOWNRENT', 'UATYP10','HOUSEHOLDER_RACE', 'FUELHEAT'] #one-hot encode these - no natural ordering


#non-dummy variables 

other_x_features = [
    'YEARMADERANGE',
    'BEDROOMS',
    'NHSLDMEM',
    'HDD30YR_PUB',
    'CDD30YR_PUB',
    'MONEYPY',
]


#categorical_features whose dummies should feed into X_features 
dummy_source_features = ['TYPEHUQ', 'KOWNRENT', 'UATYP10', 'HOUSEHOLDER_RACE', 'FUELHEAT']

import xgboost as xgb
model = xgb.XGBClassifier()
model.load_model('/project/bii_nssac/EnergyModelling/HeatPump/Code/gradient_boosting_model_windows.json')


X_features = model.get_booster().feature_names
#auto-detect the dummy columns
dummy_x_features = [
    col for col in X_features
    if any(col.startswith(f"{prefix}_") for prefix in dummy_source_features)]



digital_twin = pd.get_dummies(digital_twin, columns= dummy_source_features)

for col in digital_twin.columns:
    if col.endswith('.0'):
        digital_twin[col[:-2]] = digital_twin[col]
        digital_twin.drop(columns=[col], inplace=True)

for feature in X_features:
    if feature not in digital_twin.columns:
        digital_twin[feature] = 0
        print(feature)

print(digital_twin.columns)

digital_twin['HDD30YR_PUB'] = digital_twin['HDD65']
digital_twin['CDD30YR_PUB'] = digital_twin['CDD65']


# the model was trained on y-1, so predictions come back as 0/1/2. add one
digital_twin['TYPEGLASS'] = model.predict(digital_twin[X_features]) + 1
digital_twin['WINDOW_R'] = digital_twin['TYPEGLASS'].map({
    1: 1,
    2: 3.5,
    3: 6.5
})

assert digital_twin['WINDOW_R'].notna().all(), (
    f"unmapped TYPEGLASS values: {sorted(digital_twin.loc[digital_twin['WINDOW_R'].isna(), 'TYPEGLASS'].unique())}"
)


digital_twin['HEAT_LOSS_TERM'] = (digital_twin['ROOF_AREA'] / digital_twin['ROOF_INSULATION_R'])   + (digital_twin['TOTAL_WALL_AREA_MINUS_WINDOWS'] / digital_twin['WALL_INSULATION_R']) + (digital_twin['total_window_feet'] / digital_twin['WINDOW_R'])

assert digital_twin['HEAT_LOSS_TERM'].notna().all()


digital_twin['ninety_ninth_percentile_worst_heat_loss_btu'] = digital_twin['HEAT_LOSS_TERM'] * np.abs((digital_twin['lowest_temp_ninety_nine_percentile'] - digital_twin['indoor_temp_at_ninety_nine_percentile']))

                                                                                                
digital_twin['btu_hp_sizing_unrounded'] = digital_twin['SQFT'] * 20

heatpump_directory = pd.read_csv('/scratch/hub3nm/Energy_Use_digital_twin/ENERGY_STAR_Certified_Air-Source_Heat_Pumps_20260824.csv')

HP_REQUIRED_COLS = [
    'Heating Capacity at 47°F (Btu/h)',
    'Heating Capacity at 17°F (Btu/h)',
    'Heating Capacity at 5°F (Btu/h)',
    'Cooling Capacity (Btu/h)',
    'COP at 5°F',
]
for com in HP_REQUIRED_COLS:
    if heatpump_directory[com].dtype == object or isinstance(heatpump_directory[com].dtype, pd.StringDtype):
        heatpump_directory[com] = pd.to_numeric(
            heatpump_directory[com].astype('string').str.replace(',', '', regex=False),
            errors='coerce',
        )
    else:
        heatpump_directory[com] = pd.to_numeric(heatpump_directory[com], errors='coerce')

heatpump_directory = heatpump_directory.dropna(subset=HP_REQUIRED_COLS).copy()
print(f"{len(heatpump_directory)} heat pumps with complete capacity/COP data")


sampled_heatpumps = heatpump_directory.sample(n=1000).sort_values(
    by='Heating Capacity at 47°F (Btu/h)'
).copy()
iteration = 0
last_iterations = 0 

def assign_heat_pump (row, i):
    global iteration
    global last_iterations
    global sampled_heatpumps
    iteration += 1
    if (iteration%1000 == 1 or last_iterations != i):
        print(f"Processing row {iteration}")
        sampled_heatpumps = heatpump_directory.sample(n=1000).sort_values(
            by='Heating Capacity at 47°F (Btu/h)'
        ).copy()
        last_iterations = i
    target = row['btu_hp_sizing_unrounded']

    sampled_heatpumps['diff'] = abs(sampled_heatpumps['Heating Capacity at 47°F (Btu/h)'] - target)
    sampled_heatpumps = sampled_heatpumps.sort_values(by = 'diff', ascending = True)
    return sampled_heatpumps.iloc[i]['ENERGY STAR Unique ID']

for i in range(10):
    digital_twin[f'heatpump_{i}_by_ROT'] = digital_twin.apply(lambda row: assign_heat_pump(row, i), axis=1)

gc.collect()

heatpump_directory_shortened = heatpump_directory[['ENERGY STAR Unique ID', 'Cold Climate', 'Cooling Capacity (Btu/h)', 'Heating Capacity at 47°F (Btu/h)', 'Heating Capacity at 17°F (Btu/h)', 'Heating Capacity at 5°F (Btu/h)', 'COP at 5°F']]

heatpump_specs = heatpump_directory[['ENERGY STAR Unique ID'] + HP_REQUIRED_COLS].drop_duplicates('ENERGY STAR Unique ID')



    

specs_by_id = heatpump_specs.set_index('ENERGY STAR Unique ID')

def attach_hp_specs_fast(df, id_col):
    for c in HP_REQUIRED_COLS:
        df[c] = df[id_col].map(specs_by_id[c])


def find_capacity_for_temp(row, temp):
    """This function finds the capacity of a heatpump at a given temperature"""
    value_47 = row['Heating Capacity at 47°F (Btu/h)']
    value_17 = row['Heating Capacity at 17°F (Btu/h)']
    value_5 = row['Heating Capacity at 5°F (Btu/h)']
    value_95 = row['Cooling Capacity (Btu/h)']
    if np.isnan(temp):
        return np.nan
    if temp >= 47:
        value = ((value_95 - value_47)/(95 - 47)) * (temp - 47) + value_47
    elif temp >= 17:
        value = ((value_17 - value_47)/(-30)) * (temp - 17) + value_17
    else:
        value = ((value_5 - value_17)/(-12)) * (temp - 5) + value_5
    return max(value, 0.0)

def find_cop(row, temp):
    """This function finds the COP of a heatpump at a given temperature"""
    value_5 = row['Heating Capacity at 5°F (Btu/h)']
    value_5_cop = row['COP at 5°F']
    if np.isnan(temp) or value_5_cop == 0:
        return np.nan
    max_input = value_5 / value_5_cop
    if max_input == 0:
        return np.nan
    value = find_capacity_for_temp(row, temp)
    return value / max_input


def find_capacity_for_temp_vec(value_47, value_17, value_5, value_95, temp):
    value = np.where(
        temp >= 47,
        ((value_95 - value_47) / (95 - 47)) * (temp - 47) + value_47,
        np.where(
            temp >= 17,
            ((value_17 - value_47) / (-30)) * (temp - 17) + value_17,
            ((value_5 - value_17) / (-12)) * (temp - 5) + value_5,
        ),
    )
    value = np.clip(value, 0.0, None)
    return np.where(pd.isna(temp), np.nan, value)

def find_cop_vec(value_5, value_5_cop, capacity_at_temp):
    max_input = value_5 / value_5_cop
    result = capacity_at_temp / max_input
    invalid = pd.isna(value_5_cop) | (value_5_cop == 0) | (max_input == 0)
    return np.where(invalid, np.nan, result)

#This section finds the best matching heat pump for each digital twin based on the 99th percentile worst heat loss and temperature.

for temperature in range(-50, 150):
    heatpump_directory_shortened[f'capacity_at_{temperature}_F'] = heatpump_directory_shortened.apply(lambda row: find_capacity_for_temp(row, temperature), axis=1)
    heatpump_directory_shortened[f'cop_at_{temperature}_F'] = heatpump_directory_shortened.apply(lambda row: find_cop(row, temperature), axis=1)


digital_twin['lowest_temp_ninety_nine_percentile_rounded'] = round(digital_twin['lowest_temp_ninety_nine_percentile']).astype(int)

iteration = 0
desired_capacity_df = heatpump_directory_shortened.sample(n = 1000)
last_i = 0 
def find_heatpump_by_percentile(row, i):
    """This method finds the heat pump that is closest to the 99th percentile worst heat loss for each household, given the temperature at that percentile."""
    global iteration
    global last_i
    global desired_capacity_df
    iteration += 1
    if iteration % 1000 == 1 or last_i != i:
        print(f"Iteration: {iteration}")
        desired_capacity_df = heatpump_directory_shortened.sample(n = 1000, random_state = row['climate_key'])
        last_i = i
    temp = row['lowest_temp_ninety_nine_percentile_rounded']
    candidates = desired_capacity_df[['ENERGY STAR Unique ID', f'capacity_at_{temp}_F', f'cop_at_{temp}_F']].copy()
    candidates[f'difference_capacity_at_{temp}_F'] = abs(candidates[f'capacity_at_{temp}_F'] - row['ninety_ninth_percentile_worst_heat_loss_btu'])
    candidates = candidates.sort_values(by=f'difference_capacity_at_{temp}_F', ascending=True)
    return candidates.iloc[i]['ENERGY STAR Unique ID']


for i in range(10):
    digital_twin[f'heatpump_{i}_by_percentile'] = digital_twin.apply(lambda row: find_heatpump_by_percentile(row, i), axis=1)

gc.collect()


digit.to_parquet('/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/digital_twin_reference.parquet', index=False)
pd.Series(sorted(digit['fips'].unique()), name='fips').to_csv('fips_list.csv', index=False)



import sys
idx = int(sys.argv[1])
fips = pd.read_csv('fips_list.csv')['fips'].iloc[idx]
digit = pd.read_parquet('.../digital_twin_reference.parquet', filters=[('fips', '==', fips)])



BTU_HOUR_TO_WATTS = 0.293071070172222


TEMPS_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/temp_output'
HEAT_LOSS_DIR = '/scratch/hub3nm/digital_twin_heat_loss'

os.makedirs(HEAT_LOSS_DIR, exist_ok=True)

temps_files = sorted(
    f for f in os.listdir(TEMPS_DIR)
    if f.startswith('temps_') and f.endswith('.parquet')
)
print(f"{len(temps_files)} hourly temperature files to process")

end_time = time.perf_counter()

print("Total time elapsed:", end_time - start_time, "seconds")


list_of_fips = digital_twin['fips'].unique().tolist()


def to_utc_times(weather_day):
    tl = pd.to_datetime(weather_day['time_local'])
    if tl.dt.tz is None:
        is_dst = (weather_day.groupby([weather_day['climate_key'], tl]).cumcount() == 0).to_numpy()
        tl = tl.dt.tz_localize('America/New_York', ambiguous=is_dst, nonexistent='shift_forward')
    return tl.dt.tz_convert('UTC')


def process_fip(digital_twin_base, temps_dir, heat_loss_dir, fips):
    print(f"Processing County {fips}", flush = True)
    fip_folder = f'/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/EnergyConsumption/county_{fips}'
    os.makedirs(fip_folder, exist_ok = True)
    temperature_path = f'/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/temp_output/county_{fips}'
    day_files = os.listdir(temperature_path)
    
    digital_twin_df = digital_twin_base[digital_twin_base['fips'] == fips]
    for file in day_files:
        month = int(file.split('h')[1].split('d')[0])
        day =  int(file.split('y')[1].split('.')[0])
        weather_day = pd.read_parquet(os.path.join(temperature_path, file))
        weather_day['time_utc'] = to_utc_times(weather_day)  # NEW (DST)
        
        first_row = weather_day.iloc[0]
        year = first_row['time_local'].year
        
        first_row_fips = first_row['climate_key']
        
        weather_day_first_row_fips = weather_day[weather_day['climate_key'] == first_row_fips]
        hours_list = sorted(weather_day_first_row_fips['time_utc'].unique())  # CHANGED (DST] 23, 24 or 25 UTC timestamps
        
        process_day(year, month, day, digital_twin_df, temps_dir, heat_loss_dir, hours_list, fips, weather_day)



def aggregate_prefix(df, prefix, include_sum=False):
    
    cols = df.filter(like=prefix).columns
    if len(cols) == 0:
        return
        
    df[f'{prefix}_mean'] = df[cols].mean(axis=1)
    df[f'{prefix}_std'] = df[cols].std(axis=1, ddof=0)
    
    if include_sum:
        df[f'{prefix}_sum'] = df[cols].sum(axis=1)
        
        
    

#going to sleep. 11 PM +- 1.5 hr STD deviation

#waking up 8 AM +- 1.5 hr std deviation

def find_sleep_wake_time(df, year, month, day):
    year = int(year)
    month = int(month)
    day = int(day)
    day_object = datetime.datetime(year, month, day)
    if day_object.weekday() <= 4:
        df['time_going_sleep'] = np.round(np.random.normal(23, 1.5, size = len(df)).clip(20, 27))
        df['time_going_sleep'] = df['time_going_sleep'] % 24
        df['time_waking_up'] = np.round(np.random.normal(8, 1.5 , size = len(df)).clip(4, 11))
    else:
        df['time_going_sleep'] = np.round(np.random.normal(23.99, 2, size = len(df)).clip(20,27))
        df['time_going_sleep'] = df['time_going_sleep'] % 24
        df['time_waking_up'] = np.round(np.random.normal(8, 1.5, size = len(df)).clip(4, 11))

        

def process_day(year, month, day, digital_twin_base, temps_dir, heat_loss_dir, day_hours, fips, weather_file):
    np.random.seed(100)
    modeling_df = pd.DataFrame()
    modeling_df['climate_key'] = weather_file['climate_key'].unique()
    find_sleep_wake_time(digital_twin_base, year, month, day)
    for ts_utc in day_hours:  # for daylughtsavingtime (DST): iterate over UTC  t timestamps, keep the returned modeling_df
        modeling_df = process_hour(year, month, day, ts_utc, digital_twin_base, temps_dir, heat_loss_dir, fips, weather_file, modeling_df)
    

    base_prefixes = [
        '_COP',
        '_electric_resistance',
        '_MAX_CAPACITY',
        '_TOTAL_INPUT_W',
        'Tair', 
        '_MAX_CAPACITY_PROPER_CALC', 
        '_electric_resistance_PROPER_CALC', 
        '_COP_CAPACITY_PROPER_CALC', 
        '_TOTAL_INPUT_W_PROPER_CALC',
        '_MAX_CAPACITY_ROT',
        '_electric_resistance_ROT',
        '_COP_ROT',
        '_TOTAL_INPUT_W_ROT'
        
    ]
    
    for prefix in base_prefixes:
        aggregate_prefix(modeling_df, prefix)

    
    
    for i in range(10):
        # Proper Calc
        aggregate_prefix(modeling_df, f'_MAX_CAPACITY_PROPER_CALC{i}')
        aggregate_prefix(modeling_df, f'_electric_resistance_PROPER_CALC{i}', include_sum=True)
        aggregate_prefix(modeling_df, f'_COP_CAPACITY_PROPER_CALC{i}')
        aggregate_prefix(modeling_df, f'_TOTAL_INPUT_W_PROPER_CALC{i}', include_sum=True)
        aggregate_prefix(modeling_df, f'_UNMET_COOLING_W_PROPER_CALC{i}', include_sum=True) 

        # Rot
        aggregate_prefix(modeling_df, f'_MAX_CAPACITY_ROT{i}')
        aggregate_prefix(modeling_df, f'_electric_resistance_ROT{i}', include_sum=True)
        aggregate_prefix(modeling_df, f'_COP_ROT{i}')
        aggregate_prefix(modeling_df, f'_TOTAL_INPUT_W_ROT{i}', include_sum=True)
        aggregate_prefix(modeling_df, f'_UNMET_COOLING_W_ROT{i}', include_sum=True)  
    
    
    modeling_df.to_csv(f'/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/EnergyConsumption/county_{fips}/Output_Consumption_year{year}_month{month}_day{day}.csv')
    gc.collect()
    

    
def process_hour(year, month, day, ts_utc, digital_twin_base, temps_dir, heat_loss_dir, fips, weather_file, modeling_df): 
    np.random.seed(100 + int(year) + int(month) + int(day))

    ts_utc = pd.Timestamp(ts_utc)
    ts_local = ts_utc.tz_convert('America/New_York')
    hour = ts_local.hour
    
    time_process_began = time.perf_counter()
    dt = digital_twin_base.copy()
    
    
    weather_file_right_now = weather_file[weather_file['time_utc'] == ts_utc]  # CHANGED (DST): exact timestamp
    
    hour_string = f"t{hour}"
    
    n_before = len(dt)
    dt = pd.merge(dt, weather_file_right_now, on = ['climate_key'], validate = 'one_to_one')
    assert len(dt) == n_before, f"climate_key join lost rows: {n_before} to {len(dt)}"
    col = 'Tair'
    
    month = int(month)
    day = int(day)
    hour = int(hour)
    #CHANGE THIS SECTION DEPENDING ON WHEN PEOPLE GO TO SLEEP (RESEARCH IT)
    period_season = ''
    period_day = ''
    if month in [10, 11, 12, 1, 2, 3]:
                period_season = ''
    elif month in [4, 5, 6, 7, 8, 9]:
                period_season = 'AC'
    
    
    
    s, w = dt['time_going_sleep'], dt['time_waking_up']
    is_night = np.where(s > w, (hour >= s) | (hour < w), (hour >= s) & (hour < w))
                
                
    #if hour in range(23, 24) or hour in range(0, 7):
    #           period_day = 'NITE'

    #if period_day == 'NITE':
    #    dt['occupancy'] = 'NITE' 
    
    dt['occupancy'] = np.where(dt[hour_string] > 0, 'HOME', 'GONE')
    
    dt['night_hour'] = 0

    dt['night_hour'] = np.where(is_night, 'NITE', 'HOME')
    
    dt['night_hour'] = np.where((dt['night_hour'] == 'HOME') & (dt['occupancy'] == 'GONE'), 'GONE' , dt['night_hour'])
    

    dt['period'] = 'TEMP' + dt['night_hour'] + period_season

    #def find_indoor_from_period(row):
    #   period = row['period']
    #   return row[period]
    #dt['indoor_temp'] = dt.apply(lambda row: find_indoor_from_period(row), axis=1)

    dt['indoor_temp'] = np.nan
    for period_value in dt['period'].unique():
        mask = dt['period'] == period_value
        dt.loc[mask, 'indoor_temp'] = dt.loc[mask, period_value]

 
    dt[col] = (dt[col] * 1.8) + 32
    

    dt['_W_loss'] = dt['HEAT_LOSS_TERM'] * BTU_HOUR_TO_WATTS * np.abs((dt['indoor_temp'] - dt[col]))

    cooling = dt['indoor_temp'] < dt[col]  # NEW (cooling): outdoor warmer than setpoint

    for i in range(10):
        if i==1:
            time_process_began_small = time.perf_counter()
        
        attach_hp_specs_fast(dt, f'heatpump_{i}_by_ROT')

        dt['_MAX_CAPACITY_ROT' + str(i)] = find_capacity_for_temp_vec(
            dt['Heating Capacity at 47°F (Btu/h)'],
            dt['Heating Capacity at 17°F (Btu/h)'],
            dt['Heating Capacity at 5°F (Btu/h)'],
            dt['Cooling Capacity (Btu/h)'],
            dt[col],)
        dt['_COP_ROT' + str(i)] = find_cop_vec(
        dt['Heating Capacity at 5°F (Btu/h)'],
        dt['COP at 5°F'],
        dt['_MAX_CAPACITY_ROT' + str(i)],)

        dt['_MAX_CAPACITY_ROT' + str(i)] = dt['_MAX_CAPACITY_ROT' + str(i)] * BTU_HOUR_TO_WATTS
        dt['_electric_resistance_ROT' + str(i)] = (
                dt['_W_loss'] - dt['_MAX_CAPACITY_ROT' + str(i)]
        ).clip(lower=0)

        dt.loc[
            (dt['indoor_temp'] < dt[col]) & 
            (dt['_MAX_CAPACITY_ROT' + str(i)] < dt['_W_loss']), 
            '_electric_resistance_ROT' + str(i)
        ] = 0 #if heat pump is cooling and capacity runs out, then it doesn't need Eledctric resistence


        #  (cooling): in cooling the heat pump can only remove up to its capacity;
        # the shortfall is tracked as unmet load instead of being charged as electricity
        res = dt['_electric_resistance_ROT' + str(i)]
        cap = dt['_MAX_CAPACITY_ROT' + str(i)]
        cop = dt['_COP_ROT' + str(i)]
        hp_delivered = np.where(cooling, np.minimum(dt['_W_loss'], cap), dt['_W_loss'] - res)
        dt['_TOTAL_INPUT_W_ROT' + str(i)] = res + np.where(cop == 0, 0, hp_delivered / cop)
        dt['_UNMET_COOLING_W_ROT' + str(i)] = np.where(cooling, (dt['_W_loss'] - cap).clip(lower=0), 0)

        if i==1:
            time_process_end_small = time.perf_counter()
            print("one go small amount of time",time_process_end_small - time_process_began_small, "seconds")
        
        #dt[['climate_key', col[4:] + '_W_loss', col[4:] + '_MAX_CAPACITY_ROT' + str(i), col[4:] + '_electric_resistance_ROT' + str(i), col[4:] + '_COP_ROT' + str(i), col[4:] + '_TOTAL_INPUT_W' + str(i)]].to_parquet(os.path.join(HEAT_LOSS_DIR, f'{col[4:]}_W_loss_ROT_{i}.parquet'), index=False)


    for i in range(10):

        attach_hp_specs_fast(dt, f'heatpump_{i}_by_percentile')


        dt['_MAX_CAPACITY_PROPER_CALC' + str(i)] = find_capacity_for_temp_vec(
            dt['Heating Capacity at 47°F (Btu/h)'],
            dt['Heating Capacity at 17°F (Btu/h)'],
            dt['Heating Capacity at 5°F (Btu/h)'],
            dt['Cooling Capacity (Btu/h)'],
            dt[col],
        )
        dt['_COP_CAPACITY_PROPER_CALC' + str(i)] = find_cop_vec(
        dt['Heating Capacity at 5°F (Btu/h)'],
        dt['COP at 5°F'],
        dt['_MAX_CAPACITY_PROPER_CALC' + str(i)],
        )




        dt['_MAX_CAPACITY_PROPER_CALC' + str(i)] = dt[col[4:] + '_MAX_CAPACITY_PROPER_CALC' + str(i)] * BTU_HOUR_TO_WATTS
        dt['_electric_resistance_PROPER_CALC' + str(i)] = (
                dt['_W_loss'] - dt['_MAX_CAPACITY_PROPER_CALC' + str(i)]
        ).clip(lower=0)

        dt.loc[
            (dt['indoor_temp'] < dt[col]) & 
            (dt['_MAX_CAPACITY_PROPER_CALC' + str(i)] < dt['_W_loss']), 
            '_electric_resistance_PROPER_CALC' + str(i)
        ] = 0 #if heat pump is cooling and capacity runs out, then it doesn't need Eledctric resistence

        # same capacity cap as the ROT loop
        res = dt['_electric_resistance_PROPER_CALC' + str(i)]
        cap = dt['_MAX_CAPACITY_PROPER_CALC' + str(i)]
        cop = dt['_COP_CAPACITY_PROPER_CALC' + str(i)]
        hp_delivered = np.where(cooling, np.minimum(dt['_W_loss'], cap), dt['_W_loss'] - res)
        dt['_TOTAL_INPUT_W_PROPER_CALC' + str(i)] = res + np.where(cop == 0, 0, hp_delivered / cop)
        dt['_UNMET_COOLING_W_PROPER_CALC' + str(i)] = np.where(cooling, (dt['_W_loss'] - cap).clip(lower=0), 0)
        #dt[['climate_key', '_W_loss', '_MAX_CAPACITY_PROPER_CALC' + str(i), col[4:] + '_electric_resistance_PROPER_CALC' + str(i), col[4:] + '_COP_CAPACITY_PROPER_CALC' + str(i), col[4:] + '_TOTAL_INPUT_W_PROPER_CALC' + str(i)]].to_parquet(os.path.join(HEAT_LOSS_DIR, f'{col[4:]}_W_loss_PROPER_CALC_{i}.parquet'), index=False)

    #print(f"Saved {col[4:] + '_W_loss'} to parquet")

    dt[f'Tair_hour{hour}day{day}'] =dt['Tair'] 
    

    IMPORTANT_COLUMNS = ['climate_key', f'Tair_hour{hour}day{day}', '_W_loss']

    for i in range(10):
        IMPORTANT_COLUMNS.append(f'_MAX_CAPACITY_PROPER_CALC{i}')
        IMPORTANT_COLUMNS.append(f'_electric_resistance_PROPER_CALC{i}')
        IMPORTANT_COLUMNS.append(f'_COP_CAPACITY_PROPER_CALC{i}')
        IMPORTANT_COLUMNS.append(f'_TOTAL_INPUT_W_PROPER_CALC{i}')
        IMPORTANT_COLUMNS.append(f'_UNMET_COOLING_W_PROPER_CALC{i}')  # NEW (cooling)
        
        IMPORTANT_COLUMNS.append(f'_MAX_CAPACITY_ROT{i}')
        IMPORTANT_COLUMNS.append(f'_electric_resistance_ROT{i}')
        IMPORTANT_COLUMNS.append(f'_COP_ROT{i}')
        IMPORTANT_COLUMNS.append(f'_TOTAL_INPUT_W_ROT{i}')
        IMPORTANT_COLUMNS.append(f'_UNMET_COOLING_W_ROT{i}')  # NEW (cooling)

    IMPORTANT_COLUMNS.append('indoor_temp')
    
    target_df = dt[IMPORTANT_COLUMNS]
    
    dt_object = ts_local  #the two fall-back 1 AMs now differ (-04:00 vs -05:00)
    
    utc_time = ts_utc  # CHANGED (DST)
    
    target_df = target_df.add_suffix(f'_UTC_TIME_{utc_time}_NY_TIME_{dt_object}')
    
    target_df['climate_key'] = target_df[f'climate_key_UTC_TIME_{utc_time}_NY_TIME_{dt_object}']
    modeling_df = pd.merge(target_df, modeling_df, on='climate_key', how='inner')
    
    return modeling_df
    
    del dt
    time_process_ended = time.perf_counter()
    print(f"Finished processing hour in {time_process_ended - time_process_began:.2f} seconds")

#list_of_fips = list_of_fips[:1]
#list_of_fips[0] = 51001


digit.to_csv('digital_twin_reference.csv', index=False)

results = Parallel(n_jobs=job_count, backend="loky")(
    delayed(process_fip)(digit[digit['fips'] == fips], TEMPS_DIR, HEAT_LOSS_DIR, fips) 
    for fips in list_of_fips
)