""" Electric resistance and heat pump/ac energy use for all Virginia households. We selected households that had heat pumps in ten_seed_model_RF.ipynb. We then sized heat pumps in the preprocessing script.
All homes are assumed to have ACs since Virginia has very high AC adoption. 

 * Indoor Setpoints: Set by ATUS Data
 * Outdoor Setpoints: Set by Climate Scenario / NLDAS 2020 Data
 * Heat Pump/AC Sizing (preprocessing file) that relies on ASHP ENERGY STAR Directory.
 

"""


import os
import sys
import gc
import time
import datetime
import numpy as np
import pandas as pd

TWIN_PATH = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/digital_twin_reference_FULL.parquet'
FIPS_LIST_PATH = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/fips_list.csv'
TEMPS_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/temp_output_climate_scenarios_FULL'
HEAT_LOSS_DIR = '/scratch/hub3nm/digital_twin_heat_loss'
OUTPUT_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/EnergyConsumption_parquet_FULL'
HEATPUMP_DIRECTORY_FILE = '/scratch/hub3nm/Energy_Use_digital_twin/ENERGY_STAR_Certified_Air-Source_Heat_Pumps_20260824.csv'
BTU_HOUR_TO_WATTS = 0.293071070172222
HVAC_HP, HVAC_ER, HVAC_NG, HVAC_OTHER = 1, 2, 3, 4
SCENARIO_COLS = ['HVAC_Equipment_Scenario_1', 'HVAC_Equipment_Scenario_2', 'HVAC_Equipment_Scenario_3']

heatpump_directory = pd.read_csv(HEATPUMP_DIRECTORY_FILE)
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

heatpump_specs = heatpump_directory[['ENERGY STAR Unique ID'] + HP_REQUIRED_COLS].drop_duplicates('ENERGY STAR Unique ID')
specs_by_id = heatpump_specs.set_index('ENERGY STAR Unique ID')


def attach_hp_specs_fast(df, id_col):
    for c in HP_REQUIRED_COLS:
        df[c] = df[id_col].map(specs_by_id[c])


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


def to_utc_times(weather_day):
    tl = pd.to_datetime(weather_day['time_local'])
    if tl.dt.tz is None:
        is_dst = (weather_day.groupby([weather_day['climate_key'], tl]).cumcount() == 0).to_numpy()
        tl = tl.dt.tz_localize('America/New_York', ambiguous=is_dst, nonexistent='shift_forward')
    return tl.dt.tz_convert('UTC')


def process_fip(digital_twin_base, temps_dir, heat_loss_dir, fips, month_filter = None):
    print(f"Processing County {fips}", flush = True)
    temperature_path = os.path.join(temps_dir, f'county_{fips}')
    if not os.path.isdir(temperature_path):
        print(f"No temperature data for county {fips}, skipping", flush = True)
        return fips, "skipped"

    fip_folder = os.path.join(OUTPUT_DIR, f'county_{fips}')
    os.makedirs(fip_folder, exist_ok = True)
    day_files = os.listdir(temperature_path)

    digital_twin_df = digital_twin_base[digital_twin_base['fips'] == fips].copy()

    def md(f):
        return int(f.split('h')[1].split('d')[0]), int(f.split('y')[1].split('.')[0])
    day_files = sorted(day_files, key=md)

    for i, file in enumerate(day_files):
        month_f, day_f = md(file)
        if month_filter is not None and month_f != month_filter:
            continue
        frames = []
        for f in day_files[i:i + 2]:
            w = pd.read_parquet(os.path.join(temperature_path, f), engine="pyarrow")
            w['time_utc'] = to_utc_times(w)
            frames.append(w)
        weather_all = pd.concat(frames, ignore_index=True)
        weather_all['date_est'] = (weather_all['time_utc'] - pd.Timedelta(hours=5)).dt.tz_localize(None).dt.normalize()

        for date_est, weather_day in weather_all.groupby('date_est'):
            if (date_est.month, date_est.day) != (month_f, day_f):
                continue  # that EST date belongs to a different file's turn
            year, month, day = date_est.year, date_est.month, date_est.day

            first_fips = weather_day['climate_key'].iloc[0]
            hours_list = sorted(weather_day.loc[weather_day['climate_key'] == first_fips, 'time_utc'].unique())  # 24 EST hours

            process_day(year, month, day, digital_twin_df, temps_dir, heat_loss_dir, hours_list, fips, weather_day)
            del weather_day
        del weather_all, frames
        gc.collect()

    return fips, "done"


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

def add_avg_profiles(df):
    suffixes = sorted({c.split('_UTC_TIME_', 1)[1] for c in df.columns if c.startswith('_W_loss_UTC_TIME_')})
    new = {}
    for method in ('ROT', 'PROPER_CALC'):
        for metric in ('electric_resistance', 'TOTAL_INPUT_W', 'COOLING', 'HEATING'):
            for suf in suffixes:
                cols = [f'_{metric}_{method}{i}_UTC_TIME_{suf}' for i in range(10)]
                new[f'AVG_{metric}_{method}_UTC_TIME_{suf}'] = df[cols].mean(axis=1)
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
 
def add_hvac_specific_elements(df):
    """Add hourly electric heating and total load for each HVAC equipment scenario.
    : 1 = HP, 2 = ER, 3 = NG, 4 = OTHER.
    HP uses the modeled heat pump load. ER meets the heating load at COP 1.
    NG and OTHER use no electricity for heating. All types use the heat pump cooling load.
    
    """
    suffixes = sorted({c.split('_UTC_TIME_', 1)[1] for c in df.columns if c.startswith('_W_loss_UTC_TIME_')})
    new = {}
 
    for scenario_number, scenario_col in enumerate(SCENARIO_COLS, start=1):
        equipment = pd.to_numeric(df[scenario_col], errors='coerce')
 
        invalid = df[scenario_col].notna() & ~equipment.isin([HVAC_HP, HVAC_ER, HVAC_NG, HVAC_OTHER])
        if invalid.any():
            raise ValueError(f"Unexpected {scenario_col}: {df.loc[invalid, scenario_col].unique()[:10]}")
 
        is_hp = equipment == HVAC_HP
        is_er = equipment == HVAC_ER
        is_non_electric = equipment.isin([HVAC_NG, HVAC_OTHER])
 
        for method in ('ROT', 'PROPER_CALC'):
            for suf in suffixes:
                hp_heating = df[f'AVG_HEATING_{method}_UTC_TIME_{suf}']
                cooling = df[f'AVG_COOLING_{method}_UTC_TIME_{suf}']
                er_heating = df[f'_W_loss_UTC_TIME_{suf}'].where(hp_heating > 0, 0.0)
 
                heating = np.select(
                    [is_hp, is_er, is_non_electric],
                    [hp_heating, er_heating, 0.0],
                    default=np.nan,  # missing equipment type stays missing
                )
 
                new[f'SCENARIO{scenario_number}_HEATING_{method}_UTC_TIME_{suf}'] = heating
                new[f'SCENARIO{scenario_number}_TOTAL_{method}_UTC_TIME_{suf}'] = heating + cooling.to_numpy()
 
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
 
        
    


def process_day(year, month, day, digital_twin_base, temps_dir, heat_loss_dir, day_hours, fips, weather_file):
    np.random.seed(int(fips) * 10000 + int(month) * 100 + int(day))
    modeling_df = pd.DataFrame()
    modeling_df['climate_key'] = weather_file['climate_key'].unique()
    find_sleep_wake_time(digital_twin_base, year, month, day)
    for ts_utc in day_hours:  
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
        '_TOTAL_INPUT_W_ROT',
        '_HEATING_PROPER_CALC',
        '_COOLING_PROPER_CALC',
        '_HEATING_ROT',
        '_COOLING_ROT',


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
        aggregate_prefix(modeling_df, f'_HEATING_PROPER_CALC{i}', include_sum=True)
        aggregate_prefix(modeling_df, f'_COOLING_PROPER_CALC{i}', include_sum=True)

        # Rot
        aggregate_prefix(modeling_df, f'_MAX_CAPACITY_ROT{i}')
        aggregate_prefix(modeling_df, f'_electric_resistance_ROT{i}', include_sum=True)
        aggregate_prefix(modeling_df, f'_COP_ROT{i}')
        aggregate_prefix(modeling_df, f'_TOTAL_INPUT_W_ROT{i}', include_sum=True)
        aggregate_prefix(modeling_df, f'_UNMET_COOLING_W_ROT{i}', include_sum=True)
        aggregate_prefix(modeling_df, f'_HEATING_ROT{i}', include_sum=True)
        aggregate_prefix(modeling_df, f'_COOLING_ROT{i}', include_sum=True)

    modeling_df = add_avg_profiles(modeling_df)
    
    #SCENARIO_COLS = ['HVAC_Equipment_Scenario_1', 'HVAC_Equipment_Scenario_2','HVAC_Equipment_Scenario_3']

    modeling_df = modeling_df.merge(
    digital_twin_base[['climate_key'] + SCENARIO_COLS],
        on='climate_key',
        how='left',
        validate='one_to_one',
    )
    
    modeling_df = add_hvac_specific_elements(modeling_df)

    modeling_df.to_parquet(os.path.join(OUTPUT_DIR, f'county_{fips}', f'Output_Consumption_year{year}_month{month}_day{day}.parquet'))
    gc.collect()



def process_hour(year, month, day, ts_utc, digital_twin_base, temps_dir, heat_loss_dir, fips, weather_file, modeling_df):

    ts_utc = pd.Timestamp(ts_utc)
    ts_local = ts_utc.tz_convert('America/New_York')
    hour = ts_local.hour

    time_process_began = time.perf_counter()
    dt = digital_twin_base.copy()


    weather_file_right_now = weather_file[weather_file['time_utc'] == ts_utc]  

    hour_string = f"t{hour}"

    n_before = len(dt)
    dt = pd.merge(dt, weather_file_right_now, on = ['climate_key'], validate = 'one_to_one')
    assert len(dt) == n_before, f"climate_key join lost rows: {n_before} to {len(dt)}"
    col = 'Tair'

    month = int(month)
    day = int(day)
    hour = int(hour)
    period_season = ''
    if month in [10, 11, 12, 1, 2, 3]:
                period_season = ''
    elif month in [4, 5, 6, 7, 8, 9]:
                period_season = 'AC'

    s, w = dt['time_going_sleep'], dt['time_waking_up']
    is_night = np.where(s > w, (hour >= s) | (hour < w), (hour >= s) & (hour < w))


    dt['occupancy'] = np.where(dt[hour_string] > 0, 'HOME', 'GONE')

    dt['night_hour'] = np.where(is_night, 'NITE', 'HOME')

    dt['night_hour'] = np.where((dt['night_hour'] == 'HOME') & (dt['occupancy'] == 'GONE'), 'GONE' , dt['night_hour'])


    dt['period'] = 'TEMP' + dt['night_hour'] + period_season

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

        res = dt['_electric_resistance_ROT' + str(i)]
        cap = dt['_MAX_CAPACITY_ROT' + str(i)]
        cop = dt['_COP_ROT' + str(i)]
        hp_delivered = np.where(cooling, np.minimum(dt['_W_loss'], cap), dt['_W_loss'] - res)
        dt['_TOTAL_INPUT_W_ROT' + str(i)] = res + np.where(cop == 0, 0, hp_delivered / cop)
        dt['_UNMET_COOLING_W_ROT' + str(i)] = np.where(cooling, (dt['_W_loss'] - cap).clip(lower=0), 0)
        dt['_HEATING_ROT' + str(i)] = np.where(dt[col] - dt['indoor_temp'] < 0, dt['_TOTAL_INPUT_W_ROT' + str(i)], 0)
        dt['_COOLING_ROT' + str(i)] = np.where(dt[col] - dt['indoor_temp'] > 0, dt['_TOTAL_INPUT_W_ROT' + str(i)],0)

        if i==1:
            time_process_end_small = time.perf_counter()
            print("one go small amount of time",time_process_end_small - time_process_began_small, "seconds")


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


        dt['_MAX_CAPACITY_PROPER_CALC' + str(i)] = dt['_MAX_CAPACITY_PROPER_CALC' + str(i)] * BTU_HOUR_TO_WATTS
        dt['_electric_resistance_PROPER_CALC' + str(i)] = (
                dt['_W_loss'] - dt['_MAX_CAPACITY_PROPER_CALC' + str(i)]
        ).clip(lower=0)

        dt.loc[
            (dt['indoor_temp'] < dt[col]) &
            (dt['_MAX_CAPACITY_PROPER_CALC' + str(i)] < dt['_W_loss']),
            '_electric_resistance_PROPER_CALC' + str(i)
        ] = 0 #if heat pump is cooling and capacity runs out, then it doesn't need Eledctric resistence

        res = dt['_electric_resistance_PROPER_CALC' + str(i)]
        cap = dt['_MAX_CAPACITY_PROPER_CALC' + str(i)]
        cop = dt['_COP_CAPACITY_PROPER_CALC' + str(i)]
        hp_delivered = np.where(cooling, np.minimum(dt['_W_loss'], cap), dt['_W_loss'] - res)
        dt['_TOTAL_INPUT_W_PROPER_CALC' + str(i)] = res + np.where(cop == 0, 0, hp_delivered / cop)
        dt['_UNMET_COOLING_W_PROPER_CALC' + str(i)] = np.where(cooling, (dt['_W_loss'] - cap).clip(lower=0), 0)
        dt['_HEATING_PROPER_CALC' + str(i)] = np.where(dt[col] - dt['indoor_temp'] < 0, dt['_TOTAL_INPUT_W_PROPER_CALC' + str(i)], 0)
        dt['_COOLING_PROPER_CALC' + str(i)] = np.where(dt[col] - dt['indoor_temp'] > 0, dt['_TOTAL_INPUT_W_PROPER_CALC' + str(i)],0)

    dt[f'Tair_hour{hour}day{day}'] =dt['Tair']


    IMPORTANT_COLUMNS = ['climate_key', f'Tair_hour{hour}day{day}', '_W_loss']

    for i in range(10):
        IMPORTANT_COLUMNS.append(f'_MAX_CAPACITY_PROPER_CALC{i}')
        IMPORTANT_COLUMNS.append(f'_electric_resistance_PROPER_CALC{i}')
        IMPORTANT_COLUMNS.append(f'_COP_CAPACITY_PROPER_CALC{i}')
        IMPORTANT_COLUMNS.append(f'_TOTAL_INPUT_W_PROPER_CALC{i}')
        IMPORTANT_COLUMNS.append(f'_UNMET_COOLING_W_PROPER_CALC{i}') 
        IMPORTANT_COLUMNS.append(f'_HEATING_PROPER_CALC{i}')
        IMPORTANT_COLUMNS.append(f'_COOLING_PROPER_CALC{i}')
            
        IMPORTANT_COLUMNS.append(f'_MAX_CAPACITY_ROT{i}')
        IMPORTANT_COLUMNS.append(f'_electric_resistance_ROT{i}')
        IMPORTANT_COLUMNS.append(f'_COP_ROT{i}')
        IMPORTANT_COLUMNS.append(f'_TOTAL_INPUT_W_ROT{i}')
        IMPORTANT_COLUMNS.append(f'_UNMET_COOLING_W_ROT{i}')  
        IMPORTANT_COLUMNS.append(f'_HEATING_ROT{i}')
        IMPORTANT_COLUMNS.append(f'_COOLING_ROT{i}')

    IMPORTANT_COLUMNS.append('indoor_temp')

    target_df = dt[IMPORTANT_COLUMNS]

    dt_object = ts_local 

    utc_time = ts_utc  

    target_df = target_df.add_suffix(f'_UTC_TIME_{utc_time}_NY_TIME_{dt_object}')

    target_df['climate_key'] = target_df[f'climate_key_UTC_TIME_{utc_time}_NY_TIME_{dt_object}']
    modeling_df = pd.merge(target_df, modeling_df, on='climate_key', how='inner')
    

    del dt
    print(f"Finished processing hour in {time.perf_counter() - time_process_began:.2f} seconds", flush = True)
    return modeling_df


if __name__ == "__main__":
    idx = int(sys.argv[1])
    fips_list = pd.read_csv(FIPS_LIST_PATH)['fips'].tolist()

    county_idx, month = divmod(idx, 12)
    month += 1  

    if county_idx >= len(fips_list):
        print(f"Array index {idx} is beyond  {len(fips_list)} counties, so we haved to do", flush = True)
        sys.exit(0)

    fips = int(fips_list[county_idx])

    os.makedirs(HEAT_LOSS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok = True)
    start = time.perf_counter()
    
    
    import pyarrow.parquet as pq
    all_cols = pq.read_schema(TWIN_PATH).names
    
    #SCENARIO_COLS = ['HVAC_Equipment_Scenario_1', 'HVAC_Equipment_Scenario_2','HVAC_Equipment_Scenario_3']

    keep = ['climate_key', 'fips', 'HEAT_LOSS_TERM'] + SCENARIO_COLS +  [f't{h}' for h in range(24)] + \
           [c for c in all_cols if c.startswith('TEMP') or c.startswith('heatpump_')]
    digit = pd.read_parquet(TWIN_PATH, columns=keep, filters=[('fips', '==', fips)], engine="pyarrow")    
    
    # we only import columns we need which is faster
    
    print(f"Loaded this many households {len(digit)} households for county {fips}", flush = True)

    result = process_fip(digit, TEMPS_DIR, HEAT_LOSS_DIR, fips, month_filter=month)
    print(result, f"took it {time.perf_counter() - start:.1f} seconds", flush = True)
