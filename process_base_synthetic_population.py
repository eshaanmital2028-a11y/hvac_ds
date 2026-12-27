"""
This file will take the base synthetic population and PUMS dataset and combine them. It also combines NOAA, Urban/Rural, Electicity Prices. We map to RECS. This can be fed into the random forest heat pump adoption model. It will output a folder 
AT OUTPUT FOLDER which will have synthetic populations that can be fed into energy model.
"""


import pandas as pd
import numpy as np
import geopandas as gpd
import os
import sys
import joblib
from pathlib import Path


from constants import YEAR_MADE_RANGE_MAP, FUEL_HEAT_MAP, STATE_ELECTRICITY_PRICES, NOAA_TO_FIPS, EDUCATION_MAPPING, RACE_MAPPING, TENANCY_MAPPING


#Synthetic Populations
SYNTHETIC_DATASET_FOLDER = '/project/bii_nssac/EnergyModelling/HeatPump/Energy_Model_Complete/stateLevel/syn_pop'

#Output
OUTPUT_FOLDER = '/project/bii_nssac/EnergyModelling/HeatPump/Energy_Model_Complete/stateLevel/processed_synthetic_populations/'

#2019 ACS 5-YR
PUMS_FOLDER_P = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/csv_pus' # 2019 ACS-5-YR Person Dataset
PUMS_FOLDER_H = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/csv_hus' # 2019 ACS 5-yr Household Dataset

#Trained All-State Random Forest Classifier
RANDOM_FOREST_MODEL_FILEPATH = '/project/bii_nssac/EnergyModelling/HeatPump/Adoption/best_random_forest.joblib'

#Categorical Features in Heat Pump model
CATEGORICAL_FEATURES = ['TYPEHUQ', 'KOWNRENT', 'UATYP10','FUELHEAT','HOUSEHOLDER_RACE']

#NOAA 30-YR Average Heating/Cooling Degree Days
HDD_FILE_PATH = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/NOAA/climdiv-norm-hddccy-v1.0.0-20260506.txt'
CDD_FILE_PATH = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/NOAA/climdiv-norm-cddccy-v1.0.0-20260506.txt'

#2010 US Census Urbanized Areas
URBAN_RURAL_FILEPATH = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/tl_2017_us_uac10' 

SEED = 100

#Per-state PUMS extracts written by the 'split' step
CACHE = '/project/bii_nssac/EnergyModelling/HeatPump/Energy_Model_Complete/stateLevel/pums_cache'


RECS_FEATURES =  [
        'admin1', 'admin2', 'admin3', 'admin4', 'hid', 'puma', 'record_type', 
        'hh_unit_wt', 'rlid','residence_longitude','residence_latitude',
        'serialno', 'TYPEHUQ', 'KOWNRENT', 'YEARMADERANGE', 'BEDROOMS', 
        'MONEYPY', 'FUELHEAT', 'NHSLDMEM', 'DIVISION', 'UATYP10', 
        'ELEC_PRICE_STATE_AVG', 'HHAGE', 'DOLLAREL', 'DOLLARNG_MONTHLY', 'CDD30YR_PUB', 'HDD30YR_PUB', 'HOUSEHOLDER_RACE', 'EDUCATION'
    ]

HH_COLS = ['SERIALNO', 'ST', 'DIVISION', 'TEN', 'YBL', 'BDSP', 'ELEP', 'GASP']
P_COLS = ['SERIALNO', 'ST', 'RELP', 'AGEP', 'RAC1P', 'SCHL']


def split(folder, cols, prefix, householders=False):
    """Writes one parquet file per state, keeping only the needed columns."""
    parts = []
    for f in sorted(Path(folder).glob('*.csv')):
        use = [c for c in cols if c != 'RELP']
        if householders:
            header = pd.read_csv(f, nrows=0).columns
            if 'RELP' in header:
                key, ref = 'RELP', 0
            elif 'RELSHIPP' in header:
                key, ref = 'RELSHIPP', 20
            else:
                key, ref = 'SPORDER', 1     # person 1 is the householder
            print(f'{f.name}: householder is {key} == {ref}')
            use.append(key)
        d = pd.read_csv(f, usecols=use, dtype={'SERIALNO': str})
        parts.append(d[d[key] == ref] if householders else d)
    for st, g in pd.concat(parts, ignore_index=True).groupby('ST'):
        g.to_parquet(os.path.join(CACHE, f'{prefix}_{int(st)}.parquet'), index=False)

def read_noaa(path, name):
    """County normals for 1981-2010 (period 0009). Missing months give NaN, not 0."""
    rows = []
    with open(path) as file:
        for line in file:
            if line[7:11] != '0009':
                continue
            months = np.array([float(line[11 + i * 7:18 + i * 7]) for i in range(12)])
            total = np.nan if (months <= -9).any() else months.sum()
            rows.append((line[0:2], line[2:5], total))
    df = pd.DataFrame(rows, columns=['state_code', 'county_code', name])
    df['state_fips'] = df['state_code'].map(NOAA_TO_FIPS)
    df = df.dropna(subset=['state_fips'])
    df['county_fips_full'] = (df['state_fips'].astype(str).str.zfill(2) + df['county_code']).astype(int)
    return df[['county_fips_full', name]].drop_duplicates('county_fips_full')


def process_noaa():
    return read_noaa(HDD_FILE_PATH, 'HDD30YR_PUB'), read_noaa(CDD_FILE_PATH, 'CDD30YR_PUB')


def process_state(synth, st, hdd, cdd, rng):
    # One row per serial number in both extracts, so households are not duplicated
    houses = pd.read_parquet(os.path.join(CACHE, f'hh_{st}.parquet'))
    heads = pd.read_parquet(os.path.join(CACHE, f'p_{st}.parquet'))
    new_cols = [c for c in houses.columns if c not in synth.columns]  # avoids _x/_y columns
    df = synth.merge(houses[new_cols], left_on='serialno', right_on='SERIALNO',
                     how='inner', validate='many_to_one')
    print(f'Matched to PUMS households: {len(df)} of {len(synth)}')
    if df.empty:
        raise ValueError(f"No serial numbers match. Synthetic: {synth['serialno'].iloc[0]!r}, "
                         f"PUMS: {houses['SERIALNO'].iloc[0]!r}")
    df = df.merge(heads[['SERIALNO', 'AGEP', 'RAC1P', 'SCHL']], on='SERIALNO',
                  how='left', validate='many_to_one')

    # Urban/rural
    urban = gpd.read_file(URBAN_RURAL_FILEPATH)[['UATYP10', 'geometry']]
    points = gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df['residence_longitude'], df['residence_latitude']),
        crs='EPSG:4326').to_crs(urban.crs)
    joined = gpd.sjoin(points, urban, how='left', predicate='within')
    joined = joined[~joined.index.duplicated()]
    df = pd.DataFrame(joined.drop(columns=['geometry', 'index_right']))
    df['UATYP10'] = df['UATYP10'].fillna('R').map({'U': 1, 'C': 1, 'R': 0})

    df.loc[df['units_in_structure'] == 5, 'units_in_structure'] = 4 #We want to set apartments with 3-4 units
    df.loc[df['units_in_structure'] ==10,'units_in_structure'] = None #Change Boat RV Van ETC Index to none
    df.loc[df['units_in_structure'] > 5, 'units_in_structure'] = 5 #Change apartments with greater than 5 units to RECS codebook index 5

    df['TYPEHUQ'] = df['units_in_structure'] #Type of housing, changing name to RECS code
    df['NHSLDMEM'] = df['hh_size'].clip(upper=7) #Number of househould members

    #Change Income to RECS Indicators
    #MONEYPY is recs code (copy paste indices below )
    #"1 Less than $5,000
    #2 $5,000 - $7,499
    #3 $7,500 - $9,999
    #4 $10,000 - $12,499
    #5 $12,500 - $14,999
    #6 $15,000 - $19,999
    #7 $20,000 - $24,999
    #8 $25,000 - $29,999
    #9 $30,000 - $34,999
    #10 $35,000 - $39,999
    #11 $40,000 - $49,999
    #12 $50,000 - $59,999
    #13 $60,000 - $74,999
    #14 $75,000 - $99,999
    #15 $100,000 - $149,999
    #16 $150,000 or more"

    df['MONEYPY'] = pd.cut(
        df['hh_income'],
        bins=[-np.inf, 4999, 7499, 9999, 12499, 14999, 19999, 24999,
            29999, 34999, 39999, 49999, 59999, 74999, 99999, 149999, np.inf],
        labels=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    ).astype('Int64')

    #Now we will re-map Own/Rent Status. Synthetic Column: TEN, RECS FEATURE: KOWNRENT

    df['KOWNRENT'] = df['TEN'].map(TENANCY_MAPPING)

    #Now we will re-map Structure Age. For some reason PUMS has it as YRBLT while Synthetic has it as YBL. RECS column = YEARMADERANGE

    df['YEARMADERANGE'] = df['YBL'].map(YEAR_MADE_RANGE_MAP)
    df['BEDROOMS'] = df['BDSP']

    df['FUELHEAT'] = df['heating_fuel'].map(FUEL_HEAT_MAP)

    #RECS's own UATYP10 collapses Urban Area + Urban Cluster -> 1, Rural -> 0 (see ten_seed_model_RF.ipynb:
    #SYNTH['UATYP10'].map({'C':1,'U':1,'R':0})) - kept consistent with that downstream convention.

    df['ELEC_PRICE_STATE_AVG'] = df['ST'].map(STATE_ELECTRICITY_PRICES)
    # ELEP 1-2 and GASP 1-3 are PUMS flags (included in rent, no charge), not dollars
    df['DOLLAREL'] = df['ELEP'].where(df['ELEP'] >= 3, 0) * 12          # yearly
    df['DOLLARNG_MONTHLY'] = df['GASP'].where(df['GASP'] >= 4, 0)       # monthly

    df['county_fips_full'] = df['admin1'].astype(int) * 1000 + df['admin2'].astype(int)
    df = df.merge(hdd, on='county_fips_full', how='left')
    df = df.merge(cdd, on='county_fips_full', how='left')

    df['HHAGE'] = df['AGEP'].clip(upper=90)
    df['HOUSEHOLDER_RACE'] = df['RAC1P'].map(RACE_MAPPING)
    df['EDUCATION'] = df['SCHL'].map(EDUCATION_MAPPING)

    missing = df[RECS_FEATURES].isna().sum()
    print('Missing values:', missing[missing > 0].to_dict())

    return apply_random_forest(df[RECS_FEATURES].copy(), rng)

def apply_random_forest(df, rng):
    """Adds heat pump probability and a sampled 0/1 outcome."""
    model = joblib.load(RANDOM_FOREST_MODEL_FILEPATH)
    model.n_jobs = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
    wanted = list(model.feature_names_in_)

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype('Int64')
    X = pd.get_dummies(df, columns=CATEGORICAL_FEATURES)

    # Absent categories are fine to fill with 0. Anything else is a naming mismatch.
    prefixes = tuple(f'{c}_' for c in CATEGORICAL_FEATURES)
    bad = [c for c in wanted if c not in X.columns and not c.startswith(prefixes)]
    for col in CATEGORICAL_FEATURES:
        expected = [c for c in wanted if c.startswith(f'{col}_')]
        if expected and df[col].notna().any() and not set(expected) & set(X.columns):
            bad += expected
    if bad:
        raise ValueError(f'Model columns not produced by this script: {bad}')
    absent = [c for c in wanted if c not in X.columns]
    print('Categories absent in this state:', absent)

    df['p_heatpump_sampled'] = model.predict_proba(X.reindex(columns=wanted, fill_value=0))[:, 1]
    df['heatpump_pred_final'] = rng.binomial(1, df['p_heatpump_sampled'])
    return df
CHUNK = 500_000


def run_state(state, hdd, cdd):
    print('Processing:', state)
    out_path = os.path.join(OUTPUT_FOLDER, f'{Path(state).stem}_predicted_synthetic_population.csv')
    tmp_path = out_path + '.tmp'       # renamed only if the whole state finishes
    rng, header = None, True
    for synth in pd.read_csv(os.path.join(SYNTHETIC_DATASET_FOLDER, state),
                             dtype={'serialno': str}, chunksize=CHUNK):
        synth = synth[synth['admin2'] > -1]
        if synth.empty:
            continue
        st = int(synth['admin1'].iloc[0])
        rng = rng or np.random.default_rng([SEED, st])
        out = process_state(synth, st, hdd, cdd, rng)
        out.to_csv(tmp_path, mode='w' if header else 'a', header=header, index=False)
        header = False
    os.replace(tmp_path, out_path)

def main():
    if sys.argv[1:] == ['split']:
        os.makedirs(CACHE, exist_ok=True)
        split(PUMS_FOLDER_H, HH_COLS, 'hh')
        split(PUMS_FOLDER_P, P_COLS, 'p', householders=True)
        return
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    files = sorted(f for f in os.listdir(SYNTHETIC_DATASET_FOLDER) if 'household.csv' in f)
    i = int(os.environ['SLURM_ARRAY_TASK_ID'])
    if i >= len(files):
        print(f'No file for task {i}: only {len(files)} state files')
        return
    hdd, cdd = process_noaa()
    run_state(files[i], hdd, cdd)

if __name__ == '__main__':
    main()