"""The Virginia digital twin with ResStock insulation by region and home age. Also writes the yearly temperature array.

python build_twin_resstock.py --climate -Y 2020   # once per year: design temperatures + hourly grid
python build_twin_resstock.py --S 51 -Y 2020      # one state
sbatch build_twin.sbatch                 # one state per array task
"""
import pandas as pd
import numpy as np
import gc
import os
import xarray as xr
import time
import xgboost as xgb
from concurrent.futures import ThreadPoolExecutor
import argparse
from scipy.spatial import cKDTree


import resstock_insulation as ri
from Preprocessing.Temperature.add_climate_scenarios import adjust_real_data

OUTPUT_FOLDER = '/project/bii_nssac/EnergyModelling/HeatPump/Energy_Model_Complete/stateLevel/processed_synthetic_populations_w_insulation_heatpump' #OUTPUT_FOLDER
TWIN_PATH_NAME = '_full_insulation_windows_heatpump_twin.parquet'
HERE = os.path.dirname(os.path.abspath(__file__))

# Main Input Files
INPUTS = os.path.join(HERE, 'Preprocessing', 'Other_Inputs_Preprocessing')
SQFT_DIR = '/project/bii_nssac/EnergyModelling/SOLAR/solar_files/solar_adopter'
DIGITAL_SIMILAR_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Energy_Model_Complete/stateLevel/processed_synthetic_populations'
WINDOWS_MODEL = os.path.join(INPUTS, 'gradient_boosting_model_windows_full_US.json')
RECS_FILE = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/recs2020_public_v7.csv'
NLDAS_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/NLDAS_2019_2021/'
TIME_USE_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/OCCUPANCY'


CLIMATE_DIR = os.path.dirname(OUTPUT_FOLDER)

def climate_paths(year):
    return (os.path.join(CLIMATE_DIR, f'design_temperature_by_cell_{year}.parquet'),
            os.path.join(CLIMATE_DIR, f'nldas_hourly_F_{year}.npy'),
            os.path.join(CLIMATE_DIR, f'nldas_axes_{year}.npz'))

SEED = 100
np.random.seed(SEED)

FIPS_TO_STATE = {
    # States & D.C.
    1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA",
    8: "CO", 9: "CT", 10: "DE", 11: "DC", 12: "FL",
    13: "GA", 15: "HI", 16: "ID", 17: "IL", 18: "IN",
    19: "IA", 20: "KS", 21: "KY", 22: "LA", 23: "ME",
    24: "MD", 25: "MA", 26: "MI", 27: "MN", 28: "MS",
    29: "MO", 30: "MT", 31: "NE", 32: "NV", 33: "NH",
    34: "NJ", 35: "NM", 36: "NY", 37: "NC", 38: "ND",
    39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI",
    45: "SC", 46: "SD", 47: "TN", 48: "TX", 49: "UT",
    50: "VT", 51: "VA", 53: "WA", 54: "WV", 55: "WI",
    56: "WY",
    # Territories
    60: "AS", 66: "GU", 69: "MP", 72: "PR", 78: "VI"
}

# Main time zone of each state (lower 48 and DC)
STATE_TIMEZONE = {s: 'America/New_York' for s in
    ['CT','DC','DE','FL','GA','IN','KY','MA','MD','ME','MI','NC','NH','NJ','NY','OH','PA','RI','SC','VT','VA','WV']}
STATE_TIMEZONE.update({s: 'America/Chicago' for s in
    ['AL','AR','IL','IA','KS','LA','MN','MS','MO','NE','ND','OK','SD','TN','TX','WI']})
STATE_TIMEZONE.update({s: 'America/Denver' for s in ['CO','ID','MT','NM','UT','WY']})
STATE_TIMEZONE.update({s: 'America/Los_Angeles' for s in ['CA','NV','OR','WA']})
STATE_TIMEZONE['AZ'] = 'America/Phoenix'


INDOOR_TEMPERATURE_COLUMNS = ['TEMPHOME', 'TEMPGONE', 'TEMPNITE', 'TEMPHOMEAC', 'TEMPGONEAC', 'TEMPNITEAC']
HP_REQUIRED_COLS = [
        'Heating Capacity at 47°F (Btu/h)',
        'Heating Capacity at 17°F (Btu/h)',
        'Heating Capacity at 5°F (Btu/h)',
        'Cooling Capacity (Btu/h)',
        'COP at 5°F',
]

def find_window_info(FIPS):
    """This function will output the mean,std window to wall ratio for a state (with a FIPS code)"""
    #Import RECS 2020 (we use latest release, v7)
    recs_df = pd.read_csv(RECS_FILE, engine = 'pyarrow')
    recs_df_state = recs_df[recs_df['STATE_FIPS'] == FIPS].copy() #This filters RECS 2020 to Virginia
    window_mapping = {
        1: 1,
        2: 3,
        3: 6,
        4: 10,
        5: 16,
        6: 20,
        7: 30,
    } #This bottom codes windows (converting categorical to numeric)

    recs_df_state['WINDOWS'] = recs_df_state['WINDOWS'].map(window_mapping)

    _n_state = len(recs_df_state)

    recs_df_state['total_window_feet'] = (
        recs_df_state['WINDOWS']
        * np.random.uniform(24, 48, size=_n_state) 
        * np.random.uniform(36, 72, size=_n_state)
        / 144
    ) #This estimates the amount of windows for each household in square feet

    recs_df_state['TOTAL_WALL_AREA'] =  4 * np.sqrt(recs_df_state['SQFTEST']) * 8 #This estimates total wall area for each household
    recs_df_state['WINDOW_TO_WALL'] = recs_df_state['total_window_feet'] / recs_df_state['TOTAL_WALL_AREA'] #Ratio of window area to wall area
    window_std = recs_df_state['WINDOW_TO_WALL'].std() 
    window_mean = recs_df_state['WINDOW_TO_WALL'].mean() 
    print(f"Window to wall information collection is complete for FIPS = {FIPS}", flush = True)
    return window_mean, window_std, recs_df_state

def find_sqft(FIPS):
    """Import Digital Similar + SQFT and combine"""

    state_two_letter_abrev = FIPS_TO_STATE[FIPS]
    state_two_letter_abrev_lowercase = state_two_letter_abrev.lower()

    df_sqft = pd.read_csv(os.path.join(SQFT_DIR, f'{state_two_letter_abrev}_sqft_solar_ensemble_model.csv'), engine = 'pyarrow') #This is the digital_twin with square footage
    df_synthetic_base = pd.read_csv(os.path.join(DIGITAL_SIMILAR_DIR, f'{state_two_letter_abrev_lowercase}_household_predicted_synthetic_population.csv'), engine = 'pyarrow') #This is the EHP Digital sim
    digital_twin = pd.merge(df_synthetic_base, df_sqft, on='hid',validate = 'one_to_one') #This adds square foot to the digital twin
    assert len(digital_twin) == len(df_sqft), f"length mismatch between sqft and digital_twin for FIPS = {FIPS}"
    print(f"SQFT Digital Twin Merged with Digital Twin for FIPS = {FIPS}", flush = True)
    digital_twin['climate_key'] = digital_twin['hid'].copy()
    print(f"Finished filtering digital twin and adding climate_key for FIPS = {FIPS}", flush = True)
    
    return digital_twin



def add_climate_coords(df):
    """Round Coordinates to how they do it for the NLDAS File."""
    # The merge adds _x only if the square footage file has coordinates too
    lat = 'residence_latitude_x' if 'residence_latitude_x' in df else 'residence_latitude'
    lon = 'residence_longitude_x' if 'residence_longitude_x' in df else 'residence_longitude'
    df['lat_climate'] = np.round((df[lat] - 1/16) * 8) / 8 + 1/16
    df['lon_climate'] = np.round((df[lon] - 1/16) * 8) / 8 + 1/16
    return df


def build_climate_cache(year: int):
    """1st percentile temperature and the hour it occurs, for every land cell."""
    arrays = []
    for filename in sorted(os.listdir(os.path.join(NLDAS_DIR, str(year)))):
        if filename.startswith('.'):
            continue
        with xr.open_dataset(os.path.join(NLDAS_DIR, str(year), filename), engine="netcdf4") as data_set:
            arrays.append(data_set['Tair'].load().astype('float32'))
    temps = (xr.concat(arrays, dim='time').sortby('time').transpose('time', 'lat', 'lon') - 273.15) * 9/5 + 32
    del arrays

    cache_path, grid_path, axes_path = climate_paths(year)
    values = temps.values.astype('float32')            # (time, lat, lon)
    lats, lons, times = (temps[k].values for k in ('lat', 'lon', 'time'))
    np.save(grid_path, values)
    np.savez(axes_path, lat=lats, lon=lons, time=times)

    rows = []
    for i, lat in enumerate(lats):
        band = values[:, i, :]
        lon_idx = np.flatnonzero(~np.isnan(band).all(axis=0))   # land columns
        if lon_idx.size == 0:
            continue
        band = band[:, lon_idx]
        design = np.nanquantile(band, 0.01, axis=0)
        hour = np.nanargmin(np.abs(band - design), axis=0)
        rows.append(pd.DataFrame({
            'lat': lat, 'lon': lons[lon_idx],
            'lat_idx': i, 'lon_idx': lon_idx,
            'lowest_temp_ninety_nine_percentile': design,
            'lowest_temp_utc': times[hour]}))
    table = pd.concat(rows, ignore_index=True)
    table.to_parquet(cache_path, index=False)
    print(f"Saved {len(table)} land cells and hourly grid {values.shape} for {year}")


def extract_temperatures(df, FIPS, year):
    """Attach each home's nearest land cell from the climate cache."""
    cells = pd.read_parquet(climate_paths(year)[0])    # Coastal homes can round onto a water cell, so take the nearest cell with data
    distance, nearest = cKDTree(cells[['lat', 'lon']].to_numpy()).query(
        df[['lat_climate', 'lon_climate']].to_numpy())
    assert distance.max() < 1.0, f"a home is {distance.max():.2f} degrees from the nearest NLDAS cell"
    print(f"{(distance > 0.01).sum()} households moved to a neighboring grid cell")
    picked = cells.iloc[nearest]
    df['lat_climate_matched'] = picked['lat'].to_numpy()
    df['lon_climate_matched'] = picked['lon'].to_numpy()
    df['lat_idx'] = picked['lat_idx'].to_numpy()
    df['lon_idx'] = picked['lon_idx'].to_numpy()
    df['lowest_temp_ninety_nine_percentile'] = picked['lowest_temp_ninety_nine_percentile'].to_numpy()
    zone = STATE_TIMEZONE.get(FIPS_TO_STATE[FIPS], 'America/New_York')
    local = pd.to_datetime(picked['lowest_temp_utc'], utc=True).dt.tz_convert(zone)
    df['lowest_temp_mo_dy_hr'] = local.array
    return df


def calculate_indoor_temp(df, recs):

    for col in INDOOR_TEMPERATURE_COLUMNS:
        df[col] = np.random.normal(loc = recs[recs[col] > -2][col].mean(), scale = recs[recs[col] > -2][col].std(), size = len(df))
    return df


def add_time_use(df, FIPS):
    state_abr = FIPS_TO_STATE[FIPS]
    time_use_df = pd.read_csv(os.path.join(TIME_USE_DIR, f'houseOccupancy_{state_abr}_aggregated.csv'), engine = 'pyarrow')
    time_use_df.rename(columns={'HID': 'hid'}, inplace=True)
    df = df.merge(time_use_df, on = 'hid', how = 'left', validate = 'one_to_one')
    return df




#Find the indoor temperatures
def find_indoor_temp(df):
    """Find the indoor temperature at 1st percentile temperature"""
    n = len(df)
    rows = np.arange(n)
    stamp = df['lowest_temp_mo_dy_hr']
    month = stamp.dt.month.to_numpy()
    hour = stamp.dt.hour.to_numpy()

    t_cols = [f't{h}' for h in range(24)]
    at_home = df[t_cols].to_numpy()[rows, hour] > 0
    is_night = (hour == 23) | (hour < 7)
    is_ac = np.isin(month, [4, 5, 6, 7, 8, 9])

    period = np.select([is_night, at_home], [0, 1], default=2) + 3 * is_ac

    df['indoor_temp_at_ninety_nine_percentile'] = (
        df[INDOOR_TEMPERATURE_COLUMNS].to_numpy()[rows, period]
    )
    return df



def find_housing_charactaristics(df, window_mean, window_std):
    df['ROOF_AREA'] = 1.5 * df['SQFT'] #We estimate roof area
    df['TOTAL_WALL_AREA'] =  4 * np.sqrt(df['SQFT']) * 8 #Estimate of wall area
    df['WINDOW_TO_WALL'] = np.random.normal(loc = window_mean, scale = window_std, size=df.shape[0]).clip(0.001, 0.5)
    df['total_window_feet'] = df['WINDOW_TO_WALL'] * df['TOTAL_WALL_AREA']
    df['TOTAL_WALL_AREA_MINUS_WINDOWS'] = df['TOTAL_WALL_AREA'] - df['total_window_feet']
    return df

def add_wall_roof_insulation(df, FIPS):
    """Add Roof/Wall Insulation from ResStock"""
    REGION = ri.region_of(FIPS_TO_STATE[FIPS])
    wall_table = ri.wall_table(REGION)
    roof_table = ri.roof_table(REGION)
    df['INSULATION_REGION'] = REGION
    df['WALL_INSULATION_R'] = ri.draw(wall_table, df['YEARMADERANGE'].to_numpy())
    df['ROOF_INSULATION_R'] = ri.draw(roof_table, df['YEARMADERANGE'].to_numpy())
    print(f"Finished generating insulation columns (ResStock {REGION})", flush = True)
    return df

def window_insulation(df):
    #categorical_features whose dummies should feed into X_features
    dummy_source_features = ['TYPEHUQ', 'KOWNRENT', 'UATYP10', 'HOUSEHOLDER_RACE', 'FUELHEAT']
    model = xgb.XGBClassifier()
    model.load_model(WINDOWS_MODEL)  
    print("window glass classifier:", WINDOWS_MODEL, flush = True)
    X_features = model.get_booster().feature_names
    dummies = pd.get_dummies(df[dummy_source_features].astype('category'))
    df = pd.concat([df, dummies], axis=1)

    for col in df.columns:
        if col.endswith('.0'):
            df[col[:-2]] = df[col]
            df.drop(columns=[col], inplace=True)

    for feature in X_features:
        if feature not in df.columns:
            df[feature] = 0
            print(feature)
    # the model was trained on y-1, so predictions come back as 0/1/2. add one
    df['TYPEGLASS'] = model.predict(df[X_features]) + 1
    df['WINDOW_R'] = df['TYPEGLASS'].map({
        1: 1,
        2: 3.5,
        3: 6.5
    })

    assert df['WINDOW_R'].notna().all(), (
        f"unmapped TYPEGLASS values: {sorted(df.loc[df['WINDOW_R'].isna(), 'TYPEGLASS'].unique())}"
    )
    return df


POOL_SIZE = 1000
CHUNK_SIZE = 1000
N_WORKERS = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
ROT, PERCENTILE = 0, 1
TEMP_MIN, TEMP_MAX = -50, 149

def find_heat_loss_and_add_heat_pumps(df, N_RANKS = 1):
    """Calculate heat loss at 1st Percentile and attach heat pumps"""
    df['HEAT_LOSS_TERM'] = (df['ROOF_AREA'] / df['ROOF_INSULATION_R'])   + (df['TOTAL_WALL_AREA_MINUS_WINDOWS'] / df['WALL_INSULATION_R']) + (df['total_window_feet'] / df['WINDOW_R'])
    assert df['HEAT_LOSS_TERM'].notna().all()
    df['ninety_ninth_percentile_worst_heat_loss_btu'] = df['HEAT_LOSS_TERM'] * np.abs((df['lowest_temp_ninety_nine_percentile'] - df['indoor_temp_at_ninety_nine_percentile']))
    df['btu_hp_sizing_unrounded'] = df['SQFT'] * 20
    heatpump_directory = pd.read_csv(os.path.join(INPUTS, 'ENERGY_STAR_Certified_Air-Source_Heat_Pumps_20260824.csv'), engine = 'pyarrow')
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

    hp_ids = heatpump_directory['ENERGY STAR Unique ID'].to_numpy()
    cap_47 = heatpump_directory['Heating Capacity at 47°F (Btu/h)'].to_numpy(dtype=float)
    cap_17 = heatpump_directory['Heating Capacity at 17°F (Btu/h)'].to_numpy(dtype=float)
    cap_5 = heatpump_directory['Heating Capacity at 5°F (Btu/h)'].to_numpy(dtype=float)
    cap_95 = heatpump_directory['Cooling Capacity (Btu/h)'].to_numpy(dtype=float)
    n_pumps = len(hp_ids)
    assert n_pumps >= POOL_SIZE, f"only {n_pumps} heat pumps, need {POOL_SIZE}"
    df['lowest_temp_ninety_nine_percentile_rounded'] = (
        round(df['lowest_temp_ninety_nine_percentile']).astype(int)
    )
    temps = df['lowest_temp_ninety_nine_percentile_rounded'].to_numpy()
    assert temps.min() >= TEMP_MIN and temps.max() <= TEMP_MAX, (
        f"design temperatures {temps.min()} to {temps.max()} are outside the capacity table"
    )
    def build_capacity_table():
        """Capacity per heat pump (rows) and whole-degree temperature (columns)."""
        t = np.arange(TEMP_MIN, TEMP_MAX + 1)[None, :]
        c47, c17, c5, c95 = (a[:, None] for a in (cap_47, cap_17, cap_5, cap_95))
        above_47 = (c95 - c47) / (95 - 47) * (t - 47) + c47
        from_17_to_47 = (c17 - c47) / -30 * (t - 17) + c17
        below_17 = (c5 - c17) / -12 * (t - 5) + c5
        table = np.select([t >= 47, t >= 17], [above_47, from_17_to_47], below_17)
        return np.clip(table, 0.0, None)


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

    capacity_table = build_capacity_table()
    temp_idx = temps - TEMP_MIN
    rot_targets = df['btu_hp_sizing_unrounded'].to_numpy(dtype=float)
    heat_loss_targets = df['ninety_ninth_percentile_worst_heat_loss_btu'].to_numpy(dtype=float)
    n_households = len(df)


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

    df = pd.concat([df, pd.DataFrame(matches, index=df.index)], axis=1)

    del capacity_table, matches
    gc.collect()

    digit = df
    return digit

def set_scenarios_and_save(digit, FIPS, year):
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

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    path = os.path.join(OUTPUT_FOLDER, f'{FIPS_TO_STATE[FIPS]}_{year}{TWIN_PATH_NAME}')    
    digit.to_parquet(path, index=False)
    print(f"Saved {len(digit)} households to {path}", flush = True)


def main():
    parser = argparse.ArgumentParser(description = "Run the hvac preprocessing script.")
    parser.add_argument("--climate", action="store_true", help="Build the design temperature cache and exit")
    parser.add_argument("--S", type=int, default=None, help = "(Integer) FIPS for a state (Ex. VA is 51.)")
    parser.add_argument("--n", type=int, default=1, help="Number of heat pumps to add")
    parser.add_argument("-Y", "--year", type=int, default=2020, help="Year of NLDAS data to use (2019, 2020, or 2021)")
    args = parser.parse_args()

    if args.climate:
        build_climate_cache(args.year)
        adjust_real_data(args.year)
        return
    if args.S is None:
        parser.error('--S is required')

    #Window-to-wall
    state = args.S
    window_mean, window_std, recs_df_state = find_window_info(state)
    digital_twin = find_sqft(state)
    digital_twin = add_climate_coords(digital_twin)
    digital_twin = extract_temperatures(digital_twin, state, args.year)
    digital_twin = calculate_indoor_temp(digital_twin, recs_df_state)
    digital_twin = add_time_use(digital_twin, state)
    digital_twin = find_indoor_temp(digital_twin)
    digital_twin = find_housing_charactaristics(digital_twin, window_mean, window_std)
    digital_twin = add_wall_roof_insulation(digital_twin, state)
    digital_twin = window_insulation(digital_twin)
    digital_twin = find_heat_loss_and_add_heat_pumps(digital_twin, N_RANKS = args.n)
    set_scenarios_and_save(digital_twin, state, args.year)

if __name__ == "__main__":
    main()