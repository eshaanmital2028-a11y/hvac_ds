"""The Virginia digital twin with ResStock insulation by region and home age.

    sbatch build_twin.sbatch          (about as long as heatpump_preprocessing_steps.py)

A copy of Code/Energy_Modeling/heatpump_preprocessing_steps.py (that file is not changed). Only two things differ:

1. Wall and roof/ceiling insulation are drawn from resstock_insulation.py: the ResStock files in
   EnergyModeling_InputFiles/Insulation/Insulation for Virginia's region (CR08) and the home's YEARMADERANGE, with
   attic type and wall type summed out. Before, walls came from a hand-copied wood-frame table and the roof from
   aggregated_ceiling_file.csv.
2. It writes digital_twin_reference_FULL_resstock.parquet, a new file; digital_twin_reference_FULL.parquet and
   fips_list.csv are not touched.

Every other random draw (thermostats, windows, pump pools) is made in the same order as in the original, so the
homes, thermostats and windows are the same; heat loss and the heat pump picks change with the insulation. At the
end it compares the new twin with the original one.
"""
import pandas as pd
import numpy as np
import gc
import os
import xarray as xr
import time
import xgboost as xgb
from concurrent.futures import ThreadPoolExecutor

import resstock_insulation as ri

ORIGINAL_TWIN = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/digital_twin_reference_FULL.parquet'
TWIN_PATH = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/digital_twin_reference_FULL_resstock.parquet' #OUTPUT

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

digital_twin['climate_key'] = digital_twin['hid'].copy()
print("Finished filtering digital twin and adding climate_key", flush = True)



#=========== Everything below this is for finding 1st percentile design temperature ========


digital_twin['lat_climate'] = np.round((digital_twin['residence_latitude_x'] - 1/16) * 8) / 8 + 1/16
digital_twin['lon_climate'] = np.round((digital_twin['residence_longitude_x'] - 1/16) * 8) / 8 + 1/16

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

#One row per grid cell, so joining this onto the twin can't multiply households by 8784 hours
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

del all_temperatures_2020, design_temp_by_row, offset_from_design
gc.collect()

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




#Find the indoor temperatures

n = len(digital_twin)
rows = np.arange(n)
stamp = digital_twin['lowest_temp_mo_dy_hr']
month = stamp.dt.month.to_numpy()
hour = stamp.dt.hour.to_numpy()

t_cols = [f't{h}' for h in range(24)]
at_home = digital_twin[t_cols].to_numpy()[rows, hour] > 0
is_night = (hour == 23) | (hour < 7)
is_ac = np.isin(month, [4, 5, 6, 7, 8, 9])

period = np.select([is_night, at_home], [0, 1], default=2) + 3 * is_ac
temp_cols = ['TEMPNITE', 'TEMPHOME', 'TEMPGONE',
             'TEMPNITEAC', 'TEMPHOMEAC', 'TEMPGONEAC']
digital_twin['indoor_temp_at_ninety_nine_percentile'] = (
    digital_twin[temp_cols].to_numpy()[rows, period]
)


print("Finished generating temperature columns", flush = True)

digital_twin['ROOF_AREA'] = 1.5 * digital_twin['SQFT'] #We estimate roof area

digital_twin['TOTAL_WALL_AREA'] =  4 * np.sqrt(digital_twin['SQFT']) * 8 #Estimate of wall area
digital_twin['WINDOW_TO_WALL'] = np.random.normal(loc = window_mean, scale = window_std, size=digital_twin.shape[0]).clip(0.001, 0.5)
digital_twin['total_window_feet'] = digital_twin['WINDOW_TO_WALL'] * digital_twin['TOTAL_WALL_AREA']
digital_twin['TOTAL_WALL_AREA_MINUS_WINDOWS'] = digital_twin['TOTAL_WALL_AREA'] - digital_twin['total_window_feet']


# CHANGED: ResStock insulation by custom region and YEARMADERANGE (resstock_insulation.py) ===========

REGION = ri.region_of('VA')
wall_table = ri.wall_table(REGION)
roof_table = ri.roof_table(REGION)
digital_twin['INSULATION_REGION'] = REGION
digital_twin['WALL_INSULATION_R'] = ri.draw(wall_table, digital_twin['YEARMADERANGE'].to_numpy())
digital_twin['ROOF_INSULATION_R'] = ri.draw(roof_table, digital_twin['YEARMADERANGE'].to_numpy())

print(f"Finished generating insulation columns (ResStock {REGION})", flush = True)
# end of change 



#categorical_features whose dummies should feed into X_features
dummy_source_features = ['TYPEHUQ', 'KOWNRENT', 'UATYP10', 'HOUSEHOLDER_RACE', 'FUELHEAT']

model = xgb.XGBClassifier()
model.load_model('/project/bii_nssac/EnergyModelling/HeatPump/Code/gradient_boosting_model_windows.json')


X_features = model.get_booster().feature_names

dummies = pd.get_dummies(digital_twin[dummy_source_features].astype('category'))
digital_twin = pd.concat([digital_twin, dummies], axis=1)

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


N_RANKS = 10
POOL_SIZE = 1000
CHUNK_SIZE = 1000
N_WORKERS = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
ROT, PERCENTILE = 0, 1
TEMP_MIN, TEMP_MAX = -50, 149

hp_ids = heatpump_directory['ENERGY STAR Unique ID'].to_numpy()
cap_47 = heatpump_directory['Heating Capacity at 47°F (Btu/h)'].to_numpy(dtype=float)
cap_17 = heatpump_directory['Heating Capacity at 17°F (Btu/h)'].to_numpy(dtype=float)
cap_5 = heatpump_directory['Heating Capacity at 5°F (Btu/h)'].to_numpy(dtype=float)
cap_95 = heatpump_directory['Cooling Capacity (Btu/h)'].to_numpy(dtype=float)
n_pumps = len(hp_ids)
assert n_pumps >= POOL_SIZE, f"only {n_pumps} heat pumps, need {POOL_SIZE}"


def build_capacity_table():
    """Capacity per heat pump (rows) and whole-degree temperature (columns)."""
    t = np.arange(TEMP_MIN, TEMP_MAX + 1)[None, :]
    c47, c17, c5, c95 = (a[:, None] for a in (cap_47, cap_17, cap_5, cap_95))
    above_47 = (c95 - c47) / (95 - 47) * (t - 47) + c47
    from_17_to_47 = (c17 - c47) / -30 * (t - 17) + c17
    below_17 = (c5 - c17) / -12 * (t - 5) + c5
    table = np.select([t >= 47, t >= 17], [above_47, from_17_to_47], below_17)
    return np.clip(table, 0.0, None)


digital_twin['lowest_temp_ninety_nine_percentile_rounded'] = (
    round(digital_twin['lowest_temp_ninety_nine_percentile']).astype(int)
)
temps = digital_twin['lowest_temp_ninety_nine_percentile_rounded'].to_numpy()
assert temps.min() >= TEMP_MIN and temps.max() <= TEMP_MAX, (
    f"design temperatures {temps.min()} to {temps.max()} are outside the capacity table"
)

capacity_table = build_capacity_table()
temp_idx = temps - TEMP_MIN
rot_targets = digital_twin['btu_hp_sizing_unrounded'].to_numpy(dtype=float)
heat_loss_targets = digital_twin['ninety_ninth_percentile_worst_heat_loss_btu'].to_numpy(dtype=float)
n_households = len(digital_twin)


def match_chunk(method, rank, start):
    """Return the nth closest heat pump in a fresh pool for one household chunk."""
    stop = min(start + CHUNK_SIZE, n_households)
    # Seeding from the chunks identity makes results independent of worker count
    rng = np.random.default_rng([SEED, method, rank, start])
    pool = rng.choice(n_pumps, POOL_SIZE, replace=False)

    if method == ROT:
        capacity = cap_47[pool][None, :]
        targets = rot_targets[start:stop]
    else:
        capacity = capacity_table[pool][:, temp_idx[start:stop]].T
        targets = heat_loss_targets[start:stop]

    gap = np.abs(capacity - targets[:, None])
    return pool[np.argpartition(gap, rank, axis=1)[:, rank]]


def match_all(method, rank):
    starts = range(0, n_households, CHUNK_SIZE)
    with ThreadPoolExecutor(max_workers=N_WORKERS) as executor:
        chunks = executor.map(lambda start: match_chunk(method, rank, start), starts)
        picks = np.concatenate(list(chunks))
    return hp_ids[picks]


matches = {}
for label, method in [('ROT', ROT), ('percentile', PERCENTILE)]:
    for rank in range(N_RANKS):
        pass_start = time.perf_counter()
        matches[f'heatpump_{rank}_by_{label}'] = match_all(method, rank)
        print(
            f"{label} rank {rank}: {time.perf_counter() - pass_start:.1f}s "
            f"on {N_WORKERS} workers",
            flush=True,
        )

digital_twin = pd.concat([digital_twin, pd.DataFrame(matches, index=digital_twin.index)], axis=1)

del capacity_table, matches
gc.collect()

digit = digital_twin




#1 is Heat Pump
#2 is Electric Resistance
#3 is Natural Gas
#4 is Non-Natural Gas, Non-Electric Heating (e.g., Propane or Heating Oil)

fuelheat_mapping = {
    5: 2,
    1: 3,
    2: 4,
    3: 4,
    7: 4,
    99: 4,
    -2: 4,
}


#Scenario 1 - Baseline
digit['HVAC_Equipment_Scenario_1'] = digit['FUELHEAT'].map(fuelheat_mapping) #Baseline Scenario
digit['HVAC_Equipment_Scenario_1'] = np.where(digit['heatpump_pred_final'] == 1, 1, digit['HVAC_Equipment_Scenario_1'])

#Scenario 2 - ALL ER -> HP
digit['HVAC_Equipment_Scenario_2'] = digit['HVAC_Equipment_Scenario_1']
digit['HVAC_Equipment_Scenario_2'] = np.where(digit['HVAC_Equipment_Scenario_2'] == 2, 1, digit['HVAC_Equipment_Scenario_2'])
#Scenario 3 - ALL ER -> HP and Half of NON Natural Gas, NON Electric
digit['HVAC_Equipment_Scenario_3'] = digit['HVAC_Equipment_Scenario_2']
matching_indices = digit[digit['HVAC_Equipment_Scenario_3'] == 4].index
half_indices = pd.Series(matching_indices).sample(frac=0.5, random_state=SEED)
digit.loc[half_indices, 'HVAC_Equipment_Scenario_3'] = 1

digit.to_parquet(TWIN_PATH, index=False)

print(f"Saved {len(digit)} households across {digit['fips'].nunique()} counties to {TWIN_PATH}", flush = True)


#=========== Check against the original twin ===========
SAME = ['climate_key', 'fips', 'SQFT', 'YEARMADERANGE', 'FUELHEAT', 'HVAC_Equipment_Scenario_1', 'WINDOW_TO_WALL',
        'WINDOW_R', 'lowest_temp_ninety_nine_percentile'] + temp_cols + t_cols
old = pd.read_parquet(ORIGINAL_TWIN, columns=SAME + ['WALL_INSULATION_R', 'ROOF_INSULATION_R', 'HEAT_LOSS_TERM'])
new = digit[SAME + ['WALL_INSULATION_R', 'ROOF_INSULATION_R', 'HEAT_LOSS_TERM']].reset_index(drop=True)
assert len(old) == len(new) and (old['climate_key'].to_numpy() == new['climate_key'].to_numpy()).all(), \
    "the homes are not the same, in the same order, as in the original twin"
different = [c for c in SAME if not np.allclose(old[c].to_numpy(float), new[c].to_numpy(float), equal_nan=True)]
print("columns that should not change:", "all identical" if not different else f"DIFFERENT: {different}", flush=True)
by_age = pd.DataFrame({
    'homes': new.groupby('YEARMADERANGE').size(),
    'wall_R_before': old.groupby('YEARMADERANGE')['WALL_INSULATION_R'].mean(),
    'wall_R_now': new.groupby('YEARMADERANGE')['WALL_INSULATION_R'].mean(),
    'roof_R_before': old.groupby('YEARMADERANGE')['ROOF_INSULATION_R'].mean(),
    'roof_R_now': new.groupby('YEARMADERANGE')['ROOF_INSULATION_R'].mean(),
    'heat_loss_before': old.groupby('YEARMADERANGE')['HEAT_LOSS_TERM'].mean(),
    'heat_loss_now': new.groupby('YEARMADERANGE')['HEAT_LOSS_TERM'].mean(),
})
print("mean by YEARMADERANGE (heat loss in Btu/h per F):")
print(by_age.round(2).to_string(), flush=True)
print(f"all homes: heat loss {old['HEAT_LOSS_TERM'].mean():.1f} before, {new['HEAT_LOSS_TERM'].mean():.1f} now; "
      f"same wall R for {100 * np.mean(old['WALL_INSULATION_R'] == new['WALL_INSULATION_R']):.1f}% of homes, "
      f"same roof R for {100 * np.mean(old['ROOF_INSULATION_R'] == new['ROOF_INSULATION_R']):.1f}%", flush=True)
print("Total time elapsed:", time.perf_counter() - start_time, "seconds", flush = True)
