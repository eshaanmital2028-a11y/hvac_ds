import pandas as pd
import numpy as np
import os
import pyarrow.parquet as pq

from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

SCENARIO_COLS = ['HVAC_Equipment_Scenario_1', 'HVAC_Equipment_Scenario_2', 'HVAC_Equipment_Scenario_3']

# new[f'SCENARIO{scenario_number}_HEATING_{method}_UTC_TIME_{suf}'] = heating
# new[f'SCENARIO{scenario_number}_TOTAL_{method}_UTC_TIME_{suf}'] = heating + cooling.to_numpy()


def process_county(INPUT_CO):

    COOLING_FILTER = 'AVG_COOLING_PROPER_CALC_UTC_TIME_'

    GENERAL_FILTERS = []
    HEATING_FILTERS = []
    for i in range(1, 4):
        GENERAL_FILTER = f'SCENARIO{i}_HEATING_PROPER_CALC_UTC_TIME_'
        GENERAL_FILTERS.append(GENERAL_FILTER)
        HEATING_FILTER = f'SCENARIO{i}_TOTAL_PROPER_CALC_UTC_TIME_'
        HEATING_FILTERS.append(HEATING_FILTER)

    ALL_FILTERS = HEATING_FILTERS + GENERAL_FILTERS + [COOLING_FILTER]

    YEAR = '2020'
    list_of_days = os.listdir(INPUT_CO)
    list_of_days = [day for day in list_of_days if YEAR in day]

    list_of_day_dfs = []

    for day in list_of_days:
        parquet_path = os.path.join(INPUT_CO, day)

        parquet_file = pq.ParquetFile(parquet_path)
        all_columns = parquet_file.schema.names

        filtered_columns = [
            col for col in all_columns if any(f in col for f in ALL_FILTERS)
        ]
        filtered_columns.append('climate_key')

        df = pd.read_parquet(
            parquet_path,
            columns=filtered_columns
        )

        out_cols = [day + '_cooling']
        df[day + '_cooling'] = df[
            [col for col in filtered_columns if COOLING_FILTER in col]
        ].sum(axis=1)

        for i in range(1, 4):
            df[day + '_heating_scenario' + str(i)] = df[
                [col for col in filtered_columns if f'SCENARIO{i}_HEATING_PROPER_CALC_UTC_TIME_' in col]
            ].sum(axis=1)
            df[day + '_total_scenario' + str(i)] = df[
                [col for col in filtered_columns if f'SCENARIO{i}_TOTAL_PROPER_CALC_UTC_TIME_' in col]
            ].sum(axis=1)

            out_cols.append(day + '_heating_scenario' + str(i))
            out_cols.append(day + '_total_scenario' + str(i))

        df.set_index('climate_key', inplace=True)

        list_of_day_dfs.append(df[out_cols])

        print(f"Finished {day}")

    county_df = pd.concat(list_of_day_dfs, axis=1)
    county_df.reset_index(inplace=True)

    return county_df


def aggregate(df):
    """
    Returns (household_df, summary_df).

    household_df has one row per input row:
      sum_<metric>: the household's total over all days
      max_<metric>: the household's value on the worst day for that metric

    summary_df has one row per metric, with the worst day, the all-household
    total on that day, and the all-household total over all days.

    The worst day is the day with the largest sum across ALL households, and
    it is found separately for each metric and scenario.
    """
    metrics = {'cooling': '_cooling'}
    for i in range(1, 4):
        metrics[f'heating_scenario{i}'] = f'_heating_scenario{i}'
        metrics[f'overall_scenario{i}'] = f'_total_scenario{i}'

    household = {'climate_key': df['climate_key']}
    summary = []

    for metric, suffix in metrics.items():
        day_cols = [col for col in df.columns if col.endswith(suffix)]

        # One value per day, summed across all households
        daily_totals = df[day_cols].sum(axis=0)
        worst_col = daily_totals.idxmax()

        household[f'sum_{metric}'] = df[day_cols].sum(axis=1)
        household[f'max_{metric}'] = df[worst_col]

        summary.append({
            'metric': metric,
            'worst_day': worst_col[:-len(suffix)],
            'max_all_households': daily_totals.max(),
            'sum_all_households': daily_totals.sum(),
        })

    return pd.DataFrame(household), pd.DataFrame(summary)


def process_year(INPUT):

    OUTPUT = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/Climate_Modeling'

    INPUT_FOLDER_BASE = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP'

    OUTPUT_BASE = INPUT
    INPUT = os.path.join(INPUT_FOLDER_BASE, INPUT)

    county_list = [
        county for county in os.listdir(INPUT)
        if os.path.isdir(os.path.join(INPUT, county))
    ]

    list_of_dfs = []

    max_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))

    with ProcessPoolExecutor(max_workers=max_workers) as executor:

        futures = {
            executor.submit(
                process_county,
                os.path.join(INPUT, county)
            ): county
            for county in county_list
        }

        for future in as_completed(futures):

            county = futures[future]

            try:
                county_df = future.result()
                list_of_dfs.append(county_df)

                print(f"Completed county: {county}")

            except Exception as e:
                print(f"Error processing county {county}: {e}")
                raise

    df = pd.concat(list_of_dfs, ignore_index=True)

    household_df, summary_df = aggregate(df)

    print(summary_df.to_string(index=False))

    os.makedirs(OUTPUT, exist_ok=True)

    household_df.to_parquet(
        os.path.join(OUTPUT, OUTPUT_BASE + '.parquet'),
        index=False
    )

    summary_df.to_csv(
        os.path.join(OUTPUT, OUTPUT_BASE + '_summary.csv'),
        index=False
    )


def main():

    INPUT_FOLDERS = [
        #'EnergyConsumption_parquet_FULL',
        #'EnergyConsumption_parquet_FULL_SSP245',
        'EnergyConsumption_parquet_FULL_SSP585'
    ]

    for INPUT_FOLDER in INPUT_FOLDERS:
        process_year(INPUT_FOLDER)


if __name__ == "__main__":
    main()