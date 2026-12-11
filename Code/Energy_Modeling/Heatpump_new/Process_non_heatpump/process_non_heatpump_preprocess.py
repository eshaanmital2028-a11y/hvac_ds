import pandas as pd
import numpy as np
import gc
import os
import xarray as xr
import time
import xgboost as xgb

TWIN_PATH = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Energy_Modeling/Heatpump_new/Process_non_heatpump/process_non_heatpump_preprocess.parquet'
FIPS_LIST_PATH = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/fips_list_non_heatpump.csv'

#Script start time
start_time = time.perf_counter()

#Set the seed for all models to a constant
SEED = 100
np.random.seed(SEED)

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
digital_twin = digital_twin[(digital_twin['heatpump_pred_final'] == 0) & (digital_twin['FUELHEAT'] == 5)].reset_index(drop=True) #This filters the digital twin to only include non heat pump households electric

digital_twin['climate_key'] = digital_twin['hid'].copy()
print("Finished filtering digital twin and adding climate_key", flush = True)



def rounder_lat (lat):
    return round((lat - 1/16) / (1/8)) * (1/8) + 1/16


digital_twin['lat_climate'] = digital_twin['residence_latitude_x'].apply(rounder_lat)
digital_twin['lon_climate'] = digital_twin['residence_longitude_x'].apply(rounder_lat)




digital_twin['TEMPGONE'] = np.random.normal(loc = recs_df_virginia[recs_df_virginia['TEMPGONE'] > -2]['TEMPGONE'].mean(), scale = recs_df_virginia[recs_df_virginia['TEMPGONE'] > -2]['TEMPGONE'].std(), size = len(digital_twin))
digital_twin['TEMPHOME'] = np.random.normal(loc = recs_df_virginia[recs_df_virginia['TEMPHOME'] > -2]['TEMPHOME'].mean(), scale = recs_df_virginia[recs_df_virginia['TEMPHOME'] > -2]['TEMPHOME'].std(), size = len(digital_twin))
digital_twin['TEMPNITE'] = np.random.normal(loc = recs_df_virginia[recs_df_virginia['TEMPNITE'] > -2]['TEMPNITE'].mean(), scale = recs_df_virginia[recs_df_virginia['TEMPNITE'] > -2]['TEMPNITE'].std(), size = len(digital_twin))

digital_twin['TEMPHOMEAC'] = np.random.normal(loc = recs_df_virginia[recs_df_virginia['TEMPHOMEAC'] > -2]['TEMPHOMEAC'].mean(), scale = recs_df_virginia[recs_df_virginia['TEMPHOMEAC'] > -2]['TEMPHOMEAC'].std(), size = len(digital_twin))
digital_twin['TEMPGONEAC'] = np.random.normal(loc = recs_df_virginia[recs_df_virginia['TEMPGONEAC'] > -2]['TEMPGONEAC'].mean(), scale = recs_df_virginia[recs_df_virginia['TEMPGONEAC'] > -2]['TEMPGONEAC'].std(), size = len(digital_twin))
digital_twin['TEMPNITEAC'] = np.random.normal(loc = recs_df_virginia[recs_df_virginia['TEMPNITEAC'] > -2]['TEMPNITEAC'].mean(), scale = recs_df_virginia[recs_df_virginia['TEMPNITEAC'] > -2]['TEMPNITEAC'].std(), size = len(digital_twin))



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


#digital_twin['indoor_temp_at_ninety_nine_percentile'] = digital_twin.apply(lambda row: find_indoor(row), axis =1)

print("Finished generating temperature columns", flush = True)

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

print("Finished generating insulation columns", flush = True)



#categorical_features whose dummies should feed into X_features
dummy_source_features = ['TYPEHUQ', 'KOWNRENT', 'UATYP10', 'HOUSEHOLDER_RACE', 'FUELHEAT']
model = xgb.XGBClassifier()
model.load_model('/project/bii_nssac/EnergyModelling/HeatPump/Code/gradient_boosting_model_windows.json')


X_features = model.get_booster().feature_names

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




digit = digital_twin.copy()

digit.to_parquet(TWIN_PATH, index=False)
pd.Series(sorted(digit['fips'].unique()), name='fips').to_csv(FIPS_LIST_PATH, index=False)

print(f"Saved {len(digit)} households across {digit['fips'].nunique()} counties to {TWIN_PATH}", flush = True)
print("Total time elapsed:", time.perf_counter() - start_time, "seconds", flush = True)