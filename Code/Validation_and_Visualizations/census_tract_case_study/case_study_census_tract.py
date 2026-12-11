import pandas as pd
import numpy as np
import os
import geopandas as gpd
nhp = pd.read_parquet('/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Aggregations/Monthly_Non_heat_pump_heating/monthly_non_heatpump_heating.parquet')
hp = pd.read_parquet('/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Aggregations/Monthly_heatpump_heating/monthly_heatpump_heating.parquet')
TITLE_FONTSIZE = 25
AX_FONTSIZE = 20

print(nhp.head(10))
print(hp.head(10))

nhp_yr = nhp.groupby('climate_key')['total_heating_kWh'].sum()
hp_yr = hp.groupby('climate_key')['total_heating_kWh'].sum()

year = pd.concat([nhp_yr, hp_yr])


original_synthetic_pop = pd.read_csv('/project/bii_nssac/EnergyModelling/HeatPump/original_synthetic_population.csv')
#sqft = pd.read_csv('/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/VA_sqft_solar_ensemble_model.csv')
hp_base = pd.read_csv('/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/virginia_synthetic_households_full_results.csv', usecols = ['hid', 'HOUSEHOLDER_RACE'])
print(original_synthetic_pop.head(10))
print(*original_synthetic_pop.columns)
print(len(original_synthetic_pop['serialno'].unique()))

#residence_longitude, residence_latitude


merged_df = pd.merge(year, original_synthetic_pop, left_on = 'climate_key', right_on = 'hid', how = 'inner')
print(*merged_df.columns)
merged_df = pd.merge(merged_df, hp_base, how = 'inner', on='hid')

#merged_df = pd.merge(merged_df, sqft, left_on = 'climate_key', right_on = 'hid', how = 'inner')


census_tract_path = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/tl_2026_51_tract'
census_tract = gpd.read_file(census_tract_path)


merged_df['minority'] = 1
merged_df.loc[merged_df['HOUSEHOLDER_RACE'] == 1, 'minority'] = 0

gdf = gpd.GeoDataFrame(merged_df, geometry = gpd.points_from_xy(merged_df['residence_longitude'], merged_df['residence_latitude']), crs = "EPSG:4326")


if gdf.crs != census_tract.crs:
    census_tract = census_tract.to_crs(gdf.crs)

joined_df = gpd.sjoin(gdf, census_tract, how = 'inner', predicate = 'within')
print(joined_df.columns)

census_tract_agg = joined_df.groupby('GEOID').agg({
    'total_heating_kWh': 'mean',
    'hh_income': 'median',
    'geometry': 'first', 
    'minority': 'mean'
})


bins = [0 ,20000, 50000, 80000, 100000, 150000, 200000, 10000000000]
labels = ['<=20k', '20k to 50k', '50k to 80k', '80k to 100k', '100k to 150k', '150k to 200k', '>200k']
census_tract_agg['Income_Bracket'] = pd.cut(census_tract_agg['hh_income'], bins = bins, labels = labels, include_lowest = True,  )

import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams['font.size'] = 14
census_tract_agg['hh_income']/=1000
#Income vs. Heating Energy Use
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

clean_data1 = census_tract_agg[["hh_income", "total_heating_kWh"]].dropna()
r1, _ = pearsonr(clean_data1["hh_income"], clean_data1["total_heating_kWh"])

plt.figure()  
sns.scatterplot(
    data=census_tract_agg,
    y="total_heating_kWh",
    x="hh_income",
    hue="Income_Bracket",
    palette="coolwarm",
)
plt.xlabel("Median Ann. Income (x $1000)",fontsize = AX_FONTSIZE)
plt.ylabel("Avg. Heating Use (kWh/Year)",fontsize = AX_FONTSIZE)
plt.xlim(0, 250)
plt.title("Income vs. Heating Use", fontsize = TITLE_FONTSIZE)
plt.xticks(fontsize = AX_FONTSIZE)
plt.yticks(fontsize = AX_FONTSIZE)

plt.text(
    0.95,
    0.95,
    f"R = {r1:.2f}",
    transform=plt.gca().transAxes,
    ha="right",
    va="top",
    fontsize=12,
    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.5),
)
plt.legend(loc = 4)

plt.tight_layout()
plt.savefig(
    "/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/census_tract_case_study/case_study_census_tract.png",
    dpi=300,
)
plt.close()


clean_data2 = census_tract_agg[["minority", "hh_income"]].dropna()
r2, _ = pearsonr(clean_data2["minority"], clean_data2["hh_income"])

plt.figure()
sns.scatterplot(
    data=census_tract_agg,
    y="hh_income",
    x="minority",
    hue="Income_Bracket",
    palette="coolwarm",
)
plt.xlabel("Proportion non-white",fontsize = AX_FONTSIZE)
plt.ylabel("Median Ann. Income (x $1000)",fontsize = AX_FONTSIZE)
plt.title("Non-White vs. Income", fontsize = TITLE_FONTSIZE)
plt.legend(loc = 4)
plt.xticks(fontsize = AX_FONTSIZE)
plt.yticks(fontsize = AX_FONTSIZE)

plt.ylim(0, 250)

plt.text(
    0.95,
    0.95,
    f"R = {r2:.2f}",
    transform=plt.gca().transAxes,
    ha="right",
    va="top",
    fontsize=12,
    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.5),
)

plt.tight_layout()
plt.savefig(
    "/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/census_tract_case_study/case_study_census_tract_percent_non_white.png",
    dpi=300,
)
plt.close()

clean_data3 = census_tract_agg[["minority", "total_heating_kWh"]].dropna()
r3, _ = pearsonr(clean_data3["minority"], clean_data3["total_heating_kWh"])

plt.figure(figsize = (8,6))
sns.scatterplot(
    data=census_tract_agg,
    y="total_heating_kWh",
    x="minority",
    hue="Income_Bracket",
    palette="coolwarm",
)
plt.legend(loc = 4)
plt.xlabel("Proportion non-white",fontsize = AX_FONTSIZE)
plt.ylabel("Avg. Heating Use (kWh/Year)",fontsize = AX_FONTSIZE)
plt.title("Non-White vs. Heating Use", fontsize = TITLE_FONTSIZE)
plt.xticks(fontsize = AX_FONTSIZE)
plt.yticks(fontsize = AX_FONTSIZE)

plt.text(
    0.95,
    0.95,
    f"R = {r3:.2f}",
    transform=plt.gca().transAxes,
    ha="right",
    va="top",
    fontsize=12,
    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.5),
)

plt.tight_layout()
plt.savefig(
    "/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/census_tract_case_study/case_study_census_tract_percent_non_white_energy_consumption.png",
    dpi=300,
)
plt.close()

