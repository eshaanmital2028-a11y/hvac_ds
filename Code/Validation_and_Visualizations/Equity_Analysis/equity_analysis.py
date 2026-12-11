import pandas as pd
import numpy as np
import os
import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt

elec_price = 0.12 #2020 electricity price was 12 c/kwh
original_synthetic_pop = '/project/bii_nssac/EnergyModelling/HeatPump/original_synthetic_population.csv'
proper_calc_col = 'TOTAL_INPUT_W_PROPER_CALC_Sum'
rot_col = 'TOTAL_INPUT_W_ROT_Sum'
important_cols = ['hid', 'hh_income']
original_synthetic_population = pd.read_csv(original_synthetic_pop, usecols = important_cols)
county_fips = '51003'

input_folder = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Aggregations/Monthly/county_' + county_fips
output_df = pd.DataFrame()
summary = {}

for filepath in os.listdir(input_folder):
    if '2019' in filepath:
        continue
    year = 2020
    df = pd.read_parquet(os.path.join(input_folder, filepath))
    month = df['month'].iloc[1]
    df = pd.merge(df, original_synthetic_population, left_on = 'climate_key', right_on = 'hid')
    
    df['hvac_energy_burden'] = ((df[proper_calc_col]/1000) / (df['hh_income'] / 12)) * elec_price
    summary{month} = df

print("County " + county_fips)
energy_burden_df = pd.DataFrame(columns = ['month', 'mean_EB', 'std_EB'])




for key, value in summary.items():
    new_row = {'month': key, 'mean_EB': value['hvac_energy_burden'].mean(), 'std_EB', value['hvac_energy_burden'].std()}
    energy_burden_df = pd.concat([energy_burden_df, pd.DataFrame([new_row])], ignore_index=True)
    print(f"Key: {key}")
    print(f"Energy Burden Mean Proportion: {value['hvac_energy_burden'].mean():.2f}")
    print(f"Energy Burden Mean Proportion: {value['hvac_energy_burden'].std():.2f}")

energy_burden_df = energy_burden_df.sort_values('month')
energy_burden_df['upper'] = energy_burden_df['mean_EB'] + energy_burden_df['std_EB']
energy_burden_df['lower'] = energy_burden_df['mean_EB'] - energy_burden_df['std_EB']
fig, ax = plt.subplots(figsize=(10, 6))

energy_burden_df['month'].map({
    1: 'Jan',
    2: 'Feb',
    3: 'Mar',
    4: 'Apr',
    5: 'May',
    6: 'Jun',
    7: 'Jul',
    8: 'Aug',
    9: 'Sep',
    10: 'Oct',
    11: 'Nov',
    12: 'Dec',
})

sns.lineplot(
    data = energy_burden_df,
    x= "month",
    y="mean_EB",
    marker="o",
    ax=ax)
ax.fill_between(
    df["month"],
    df["lower"],
    df["upper"],
    alpha=0.25
)
ax.set(
    xlabel="Month",
    ylabel="Virginia mean HVAC energy burden",
    title="Monthly Mean Energy Burden ± 1 SD"
)

plt.tight_layout()
plt.savefig('/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Equity_Analysis/virginia_energy_burden.png')



    

