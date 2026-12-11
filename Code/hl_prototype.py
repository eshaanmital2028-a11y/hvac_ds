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
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import re
import os

SEED = 100
np.random.seed(100)

start_time = time.perf_counter()


recs_file = '/scratch/hub3nm/HeatPumpProject/Energy_Use_digital_twin/recs2020_public_v7.csv'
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

recs_df_virginia['WINDOW_TO_WALL'] = recs_df_virginia['total_window_feet'] / recs_df_virginia['TOTAL_WALL_AREA'] 

window_std = recs_df_virginia['WINDOW_TO_WALL'].std() #This gives us the distribution of window to wall
window_mean = recs_df_virginia['WINDOW_TO_WALL'].mean() #This gives us the average window to wall ratio

print("Window to wall mapping is complete")


df_sqft = pd.read_csv('/scratch/hub3nm/Energy_Use_digital_twin/VA_sqft_solar_ensemble_model.csv') #This is the digital_twin with square footage
df_synthetic_base = pd.read_csv('/scratch/hub3nm/Energy_Use_digital_twin/virginia_synthetic_households_full_results.csv') #This is the EHP Digital twin
digital_twin = pd.merge(df_synthetic_base, df_sqft, on='hid',validate = 'one_to_one') #This adds square foot to the digital twin




assert len(digital_twin) == len(df_sqft), "length mismatch between sqft and digital_twin"

#Filter Analysis to Heat Pump Households
digital_twin = digital_twin[digital_twin['heatpump_pred_final'] == 1].reset_index(drop=True) #This filters the digital twin to only include heat pump households



digital_twin['climate_key'] = digital_twin.index #THis assigns climate id, in the same order used to write temps_.parquet



# ! remove the sample for the real run!

digital_twin['climate_key'] = digital_twin['hid'].copy()
print("Finished generating digital twin with square footage and heat pump households")


counter = 0

all_temperatures_2020 = pd.DataFrame()
folder_path = '/scratch/hub3nm/Energy_Use_digital_twin/NLDAS'
print(len(os.listdir(folder_path)))

for filename in os.listdir(folder_path):
    if filename.startswith('.'):
        continue
    file_path = os.path.join(folder_path, filename)
    data_set =xr.open_dataset(file_path, engine="netcdf4")
    temperature_C = data_set['Tair'] - 273.15
    temp_df = temperature_C.to_dataframe().reset_index()
    temp_df['time'] = pd.to_datetime(temp_df['time'], utc=True)
    temp_df['time_local'] = temp_df['time'].dt.tz_convert('America/New_York')

    all_temperatures_2020 = pd.concat([all_temperatures_2020, temp_df], ignore_index=True, axis = 0)
    counter += 1
    print(counter)




def rounder_lat (lat):
    return round((lat - 1/16) / (1/8)) * (1/8) + 1/16


digital_twin['lat_climate'] = digital_twin['residence_latitude_x'].apply(rounder_lat)
digital_twin['lon_climate'] = digital_twin['residence_longitude_x'].apply(rounder_lat)


all_temperatures_2020_unique = all_temperatures_2020['time_local'].drop_duplicates()
all_temperatures_2020_unique.to_csv('all_temperatures_2020.csv')





output_dir = '/scratch/hub3nm/digital_twin_zipped'
os.makedirs(output_dir, exist_ok=True)

date_list = all_temperatures_2020_unique.tolist()
temp_by_date = dict(tuple(all_temperatures_2020.groupby('time')))
digital_twin = digital_twin.reset_index(drop=True)

digital_twin.to_parquet(os.path.join(output_dir, 'digital_twin_reference.parquet'), index=False)


date_list = all_temperatures_2020_unique.tolist()
temp_by_date = dict(tuple(all_temperatures_2020.groupby('time')))

# keep only what's needed for the join, to minimize memory per merge
dt_keys = digital_twin[['climate_key', 'lat_climate', 'lon_climate']]

hours = (all_temperatures_2020[['time']].drop_duplicates()
         .sort_values('time').reset_index(drop=True))
hours['hour_index'] = hours.index
hours['time_local'] = hours['time'].dt.tz_convert('America/New_York')
hours['local_month'] = hours['time_local'].dt.month
hours['local_day']   = hours['time_local'].dt.day
hours['local_hour']  = hours['time_local'].dt.hour
hours.to_parquet(os.path.join(output_dir, 'hour_index.parquet'), index=False)

for row in hours.itertuples():
    temp_slice = temp_by_date[row.time]
    df_merged = pd.merge(dt_keys, temp_slice,
                         left_on=['lat_climate','lon_climate'],
                         right_on=['lat','lon'], how='left')[['climate_key','Tair']]
    df_merged.to_parquet(
        os.path.join(output_dir, f'temps_{row.hour_index:04d}.parquet'),
        compression='snappy', index=False)
    
    del df_merged
    if row.hour_index % 200 == 0:
        gc.collect()

print("finished with saving climate files!!!!")



#=========== Everything below this is for finding 1st percentile design temperature ========

counter = 0
all_temperatures_2020 = pd.DataFrame()
folder_path = '/scratch/hub3nm/Energy_Use_digital_twin/NLDAS'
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



roof_insulation_df = pd.read_csv('/scratch/hub3nm/HeatPumpProject/Energy_Use_digital_twin/aggregated_ceiling_file.csv')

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

# North Carolina (37), Virginia(51), Maryland(24), West Virginia(54), Tennessee(47), Kentucky(21)
allowed_set_states = {37, 51, 24, 54, 47, 21}

#allowed_set_states = {10, 11, 12, 13, 24, 37, 45, 51, 54} #south atlantic states
recs_df_virginia = recs_df[recs_df['STATE_FIPS'].isin(allowed_set_states)].copy()
#recs_df_virginia = recs_df[recs_df['STATE_FIPS'] == 51]


"""
1 Yes, a manual or non-programmable thermostat: 158
2 Yes, a programmable thermostat: 218
3 Yes, a “smart” or Internet-connected thermostat: 49
0 Does not have thermostat for heating or cooling: 26
-2 Not applicable: 0
"""

#We need to do regression to find #TEMPHOME, TEMPGONE, TEMPNITE, TEMPHOMEAC, TEMPGONEAC, TEMPNITEAC

urban_rural_mapping = {'C': 1, 'U': 1, 'R': 0}
recs_df_virginia['UATYP10'] = recs_df_virginia['UATYP10'].map(urban_rural_mapping) #mapping urban to 1 and rural to 0

recs_df_virginia = recs_df_virginia[recs_df_virginia['FUELHEAT'] > -1 ] 

features = ['TYPEHUQ', 'KOWNRENT','YEARMADERANGE','BEDROOMS',
            'MONEYPY','NHSLDMEM', 'UATYP10',
            'HDD30YR_PUB','CDD30YR_PUB','HOUSEHOLDER_RACE','FUELHEAT']


categorical_features = ['TYPEHUQ', 'KOWNRENT', 'UATYP10','HOUSEHOLDER_RACE', 'FUELHEAT'] #one-hot encode these - no natural ordering

#Check if there are a lot of N/A Values
neg_two_counts = (recs_df_virginia[features] == -2).sum()
print(neg_two_counts) #-2 is N/A Value for RECS



recs_df_virginia = pd.get_dummies(recs_df_virginia, columns=categorical_features, drop_first = True)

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


#auto-detect the dummy columns
dummy_x_features = [
    col for col in recs_df_virginia.columns
    if any(col.startswith(f"{prefix}_") for prefix in dummy_source_features)
]

X_features = other_x_features + dummy_x_features

recs_df_virginia = recs_df_virginia[recs_df_virginia['TYPEGLASS'] > -1]

X = recs_df_virginia[X_features]
y = recs_df_virginia['TYPEGLASS']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=100) 
y_train = y_train  - 1
y_test = y_test - 1


pipeline = Pipeline(
    [("xgb", xgboost.XGBClassifier(eval_metric="logloss", random_state = 100))]
)

param_grid = {
    "xgb__max_depth": [3, 5, 7],
    "xgb__learning_rate": [0.01, 0.1, 0.2],
    "xgb__n_estimators": [50, 100, 200, 400, 600, 1000],
    "xgb__subsample": [0.6, 0.8, 1.0],

}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,  # 5 fld cross-validation
    scoring="accuracy",
    verbose=1,
    n_jobs=-1,  #parallelization
)


grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best CV Score: {grid_search.best_score_:.4f}")
test_accuracy = grid_search.score(X_test, y_test)
print(f"Test Accuracy: {test_accuracy:.4f}")

xgb = grid_search.best_estimator_.named_steps['xgb']
y_pred_xgb = xgb.predict(X_test)
print(accuracy_score(y_test, y_pred_xgb))
print(confusion_matrix(y_test, y_pred_xgb))
print(classification_report(y_test, y_pred_xgb))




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
digital_twin['TYPEGLASS'] = xgb.predict(digital_twin[X_features]) + 1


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


def attach_hp_specs(df, id_col):
    """This function attaches the heat pump specs to the digital twin dataframe based on the heat pump id column"""
    specs = df[[id_col]].merge(
        heatpump_specs,
        left_on=id_col, right_on='ENERGY STAR Unique ID',
        how='left', validate='many_to_one',
    )
    assert len(specs) == len(df)
    df[HP_REQUIRED_COLS] = specs[HP_REQUIRED_COLS].values
    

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



BTU_HOUR_TO_WATTS = 0.293071070172222

digit = digital_twin.copy()

TEMPS_DIR = '/scratch/hub3nm/digital_twin_zipped'
HEAT_LOSS_DIR = '/scratch/hub3nm/digital_twin_heat_loss'

os.makedirs(HEAT_LOSS_DIR, exist_ok=True)

temps_files = sorted(
    f for f in os.listdir(TEMPS_DIR)
    if f.startswith('temps_') and f.endswith('.parquet')
)
print(f"{len(temps_files)} hourly temperature files to process")


electricity_use_aggregated = pd.DataFrame()


end_time = time.perf_counter()

print("Total time elapsed:", end_time - start_time, "seconds")




def process_hour(row, digital_twin_base, temps_dir, heat_loss_dir):

    time_process_began = time.perf_counter()


    print(f"Processing hour {row['hour_index']}")
    dt = digital_twin_base.copy()
    day_df = pd.read_parquet(os.path.join(TEMPS_DIR, f'temps_{row["hour_index"]:04d}.parquet'))
    month, day, hour = row["local_month"], row["local_day"], row["local_hour"]
    hour_string = f"t{hour}"
    col = f'Tair_{row["hour_index"]:04d}'

    print(f"Month: {month}, Day: {day}, Hour: {hour}")
    day_df = day_df.rename(columns={
        'Tair': col
    })
    n_before = len(dt)
    dt = pd.merge(dt, day_df, on = ['climate_key'], validate = 'one_to_one')
    assert len(dt) == n_before, f"climate_key join lost rows: {n_before} to {len(dt)}"

    month = int(month)
    day = int(day)
    hour = int(hour)
    hour_string = f"t{hour}"

    period_season = ''
    period_day = ''
    if month in [10, 11, 12, 1, 2, 3]:
                period_season = ''
    elif month in [4, 5, 6, 7, 8, 9]:
                period_season = 'AC'
    if hour in range(23, 24) or hour in range(0, 7):
                period_day = 'NITE'

    if period_day == 'NITE':
        dt['occupancy'] = 'NITE'
    else:
        dt['occupancy'] = np.where(dt[hour_string] > 0, 'HOME', 'GONE')

    dt['period'] = 'TEMP' + dt['occupancy'] + period_season

    #def find_indoor_from_period(row):
    #   period = row['period']
    #   return row[period]
    #dt['indoor_temp'] = dt.apply(lambda row: find_indoor_from_period(row), axis=1)

    dt['indoor_temp'] = np.nan
    for period_value in dt['period'].unique():
        mask = dt['period'] == period_value
        dt.loc[mask, 'indoor_temp'] = dt.loc[mask, period_value]


    
    dt[col] = (dt[col] * 1.8) + 32

    dt[col[4:] + '_W_loss'] = dt['HEAT_LOSS_TERM'] * BTU_HOUR_TO_WATTS * np.abs((dt['indoor_temp'] - dt[col]))

    for i in range(10):
        if i==1:
            time_process_began_small = time.perf_counter()
        
        attach_hp_specs_fast(dt, f'heatpump_{i}_by_ROT')


        #dt[col[4:] + '_MAX_CAPACITY_ROT' + str(i)] = dt.apply(lambda row: find_capacity_for_temp(row, row[col]), axis=1)
        #dt[col[4:] + '_COP_ROT' + str(i)] = dt.apply(lambda row: find_cop(row, row[col]), axis=1)

        dt[col[4:] + '_MAX_CAPACITY_ROT' + str(i)] = find_capacity_for_temp_vec(
            dt['Heating Capacity at 47°F (Btu/h)'],
            dt['Heating Capacity at 17°F (Btu/h)'],
            dt['Heating Capacity at 5°F (Btu/h)'],
            dt['Cooling Capacity (Btu/h)'],
            dt[col],)
        dt[col[4:] + '_COP_ROT' + str(i)] = find_cop_vec(
        dt['Heating Capacity at 5°F (Btu/h)'],
        dt['COP at 5°F'],
        dt[col[4:] + '_MAX_CAPACITY_ROT' + str(i)],)

        dt[col[4:] + '_MAX_CAPACITY_ROT' + str(i)] = dt[col[4:] + '_MAX_CAPACITY_ROT' + str(i)] * BTU_HOUR_TO_WATTS
        dt[col[4:] + '_electric_resistance_ROT' + str(i)] = (
                dt[col[4:] + '_W_loss'] - dt[col[4:] + '_MAX_CAPACITY_ROT' + str(i)]
        ).clip(lower=0)

        dt.loc[
            (dt['indoor_temp'] < dt[col]) & 
            (dt[col[4:] + '_MAX_CAPACITY_ROT' + str(i)] < dt[col[4:] + '_W_loss']), 
            col[4:] + '_electric_resistance_ROT' + str(i)
        ] = 0 #if heat pump is cooling and capacity runs out, then it doesn't need Eledctric resistence


        dt[col[4:] + '_TOTAL_INPUT_W' + str(i)] = dt[col[4:] + '_electric_resistance_ROT' + str(i)] + (dt[col[4:] + '_W_loss'] - dt[col[4:] + '_electric_resistance_ROT' + str(i)]) / dt[col[4:] + '_COP_ROT' + str(i)]

        if i==1:
            time_process_end_small = time.perf_counter()
            print("one go small amount of time",time_process_end_small - time_process_began_small, "seconds")
        
        dt[['climate_key', col[4:] + '_W_loss', col[4:] + '_MAX_CAPACITY_ROT' + str(i), col[4:] + '_electric_resistance_ROT' + str(i), col[4:] + '_COP_ROT' + str(i), col[4:] + '_TOTAL_INPUT_W' + str(i)]].to_parquet(os.path.join(HEAT_LOSS_DIR, f'{col[4:]}_W_loss_ROT_{i}.parquet'), index=False)


    for i in range(10):

        attach_hp_specs_fast(dt, f'heatpump_{i}_by_percentile')

        #dt[col[4:] + '_MAX_CAPACITY_PROPER_CALC' + str(i)] = dt.apply(lambda row: find_capacity_for_temp(row, row[col]), axis=1)

        dt[col[4:] + '_MAX_CAPACITY_PROPER_CALC' + str(i)] = find_capacity_for_temp_vec(
            dt['Heating Capacity at 47°F (Btu/h)'],
            dt['Heating Capacity at 17°F (Btu/h)'],
            dt['Heating Capacity at 5°F (Btu/h)'],
            dt['Cooling Capacity (Btu/h)'],
            dt[col],
        )
        dt[col[4:] + '_COP_CAPACITY_PROPER_CALC' + str(i)] = find_cop_vec(
        dt['Heating Capacity at 5°F (Btu/h)'],
        dt['COP at 5°F'],
        dt[col[4:] + '_MAX_CAPACITY_PROPER_CALC' + str(i)],
        )
        #dt[col[4:] + '_COP_CAPACITY_PROPER_CALC' + str(i)] = dt.apply(lambda row: find_cop(row, row[col]), axis=1)




        dt[col[4:] + '_MAX_CAPACITY_PROPER_CALC' + str(i)] = dt[col[4:] + '_MAX_CAPACITY_PROPER_CALC' + str(i)] * BTU_HOUR_TO_WATTS
        dt[col[4:] + '_electric_resistance_PROPER_CALC' + str(i)] = (
                dt[col[4:] + '_W_loss'] - dt[col[4:] + '_MAX_CAPACITY_PROPER_CALC' + str(i)]
        ).clip(lower=0)

        dt.loc[
            (dt['indoor_temp'] < dt[col]) & 
            (dt[col[4:] + '_MAX_CAPACITY_PROPER_CALC' + str(i)] < dt[col[4:] + '_W_loss']), 
            col[4:] + '_electric_resistance_PROPER_CALC' + str(i)
        ] = 0 #if heat pump is cooling and capacity runs out, then it doesn't need Eledctric resistence

        dt[col[4:] + '_TOTAL_INPUT_W_PROPER_CALC' + str(i)] = dt[col[4:] + '_electric_resistance_PROPER_CALC' + str(i)] + (dt[col[4:] + '_W_loss'] - dt[col[4:] + '_electric_resistance_PROPER_CALC' + str(i)]) / dt[col[4:] + '_COP_CAPACITY_PROPER_CALC' + str(i)]
        dt[['climate_key', col[4:] + '_W_loss', col[4:] + '_MAX_CAPACITY_PROPER_CALC' + str(i), col[4:] + '_electric_resistance_PROPER_CALC' + str(i), col[4:] + '_COP_CAPACITY_PROPER_CALC' + str(i), col[4:] + '_TOTAL_INPUT_W_PROPER_CALC' + str(i)]].to_parquet(os.path.join(HEAT_LOSS_DIR, f'{col[4:]}_W_loss_PROPER_CALC_{i}.parquet'), index=False)

    print(f"Saved {col[4:] + '_W_loss'} to parquet")

    del dt
    gc.collect()
    time_process_ended = time.perf_counter()
    print(f"Finished processing hour {row['hour_index']} in {time_process_ended - time_process_began:.2f} seconds")


fork_context = mp.get_context("fork")

row_dict = {row.Index: row._asdict() for row in hours.itertuples()}

digit.to_csv('digital_twin_reference.csv', index=False)

results = Parallel(n_jobs=-1, backend="loky", context=fork_context)(
    delayed(process_hour)(row_dict[row.Index], digit, TEMPS_DIR, HEAT_LOSS_DIR) 
    for row in hours.itertuples()
)
