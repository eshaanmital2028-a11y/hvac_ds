import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt


input_synthetic_pop = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/virginia_synthetic_households_full_results.csv'
input_synthetic_energy = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Yearly_aggregation/Yearly_HP_aggregated.csv'
input_sqft = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/VA_sqft_solar_ensemble_model.csv'

output_path = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Comparison_with_RECS/digital_similar_binned.csv'


columns_we_want = ['NHSLDMEM', 'SQFTRANGE', 'MONEYPY']
synthetic_pop = pd.read_csv(input_synthetic_pop)
synthetic_energy = pd.read_csv(input_synthetic_energy)
synthetic_sqft = pd.read_csv(input_sqft)

assert 'residence_longitude' in synthetic_pop.columns.to_list()
#assert 'residence_longitude' in synthetic_energy.columns.to_list()
#assert 'residence_longitude' in synthetic_sqft.columns.to_list()

synthetic_pop['NHSLDMEM'] = np.where(synthetic_pop['NHSLDMEM'] > 7, 7, synthetic_pop['NHSLDMEM'])

combined_df = pd.merge(synthetic_energy, synthetic_pop, how = 'inner', left_on = 'climate_key', right_on = 'hid')
combined_df = pd.merge(combined_df, synthetic_sqft, how = 'inner', left_on = 'climate_key', right_on = 'hid')
output_dfs = []



#Print energy use 
mean_KWH = (combined_df['TOTAL_INPUT_W_PROPER_CALC_Sum']/1000).mean()
median_KWH = (combined_df['TOTAL_INPUT_W_PROPER_CALC_Sum']/1000).median()
percentiles = (combined_df['TOTAL_INPUT_W_PROPER_CALC_Sum']/1000).quantile([0.05, 0.07, 0.25, 0.95])
print(f"Mean: {mean_KWH}")
print(f"Median: {median_KWH}")
print(f"5th Percentile: {percentiles[0.05]}")
print(f"7th Percentile: {percentiles[0.07]}")
print(f"25th Percentile: {percentiles[0.25]}")
print(f"95th Percentile: {percentiles[0.95]}")


assert 'residence_longitude_y' in combined_df.columns.to_list()

for col in columns_we_want:
    
    df = combined_df.groupby(col, as_index=False).agg(
    mean=('TOTAL_INPUT_W_PROPER_CALC_Sum', 'mean'),
    count=('TOTAL_INPUT_W_PROPER_CALC_Sum', 'count')
    )

    df = df.rename(columns={col: 'bin_value'})
    df['demographic_category'] = col
    output_dfs.append(df)
        

final_df = pd.concat(output_dfs)
final_df = final_df[['demographic_category', 'bin_value', 'mean', 'count']]
final_df['mean']/=1000
final_df.to_csv(output_path, index = False)

income_ranges = {
    1: "Less than $5,000",
    2: "$5,000 - $7,499",
    3: "$7,500 - $9,999",
    4: "$10,000 - $12,499",
    5: "$12,500 - $14,999",
    6: "$15,000 - $19,999",
    7: "$20,000 - $24,999",
    8: "$25,000 - $29,999",
    9: "$30,000 - $34,999",
    10: "$35,000 - $39,999",
    11: "$40,000 - $49,999",
    12: "$50,000 - $59,999",
    13: "$60,000 - $74,999",
    14: "$75,000 - $99,999",
    15: "$100,000 - $149,999",
    16: "$150,000 or more"
}

square_footage_ranges = {
    1: "Less than 600 square feet",
    2: "600 to 799 square feet",
    3: "800 to 999 square feet",
    4: "1,000 to 1,499 square feet",
    5: "1,500 to 1,999 square feet",
    6: "2,000 to 2,499 square feet",
    7: "2,500 to 2,999 square feet",
    8: "3,000 square feet or more"
}

#We have binned data from RECS and synthetic. Now we need to compare the mean annual energy use.
other_bin_filepath = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Comparison_with_RECS/recs_binning.csv'
recs_df = pd.read_csv(other_bin_filepath)

plot_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Comparison_with_RECS/'

sns.set_theme(style='whitegrid', font_scale=1.4)

RECS_NAME = 'RECS'
SYNTH_NAME = 'Digital Similar'
palette = {RECS_NAME: '#4C72B0', SYNTH_NAME: '#DD8452'}

income_ranges_plot = {k: v.replace('$', r'\$') for k, v in income_ranges.items()}

category_info = {
    'NHSLDMEM': ('Number of Household Members', None),
    'SQFTRANGE': ('Square Footage', square_footage_ranges),
    'MONEYPY': ('Income', income_ranges_plot),
}

for col in columns_we_want:
    axis_label, label_map = category_info[col]

    recs_part = recs_df[recs_df['demographic_category'] == col].assign(identifier=RECS_NAME)
    synth_part = final_df[final_df['demographic_category'] == col].assign(identifier=SYNTH_NAME)
    relevant_df = pd.concat([recs_part, synth_part], ignore_index=True)

    codes = sorted(relevant_df['bin_value'].unique())
    if label_map is None:
        label_map = {c: str(int(c)) for c in codes}
    order = [label_map[c] for c in codes]
    relevant_df['bin_value'] = relevant_df['bin_value'].map(label_map)

    recs_counts = relevant_df[relevant_df['identifier'] == RECS_NAME].set_index('bin_value')['count']
    recs_sample_sizes = [f"N={recs_counts[b]}" if b in recs_counts.index else "" for b in order]

    fig, ax = plt.subplots(figsize=(12, max(5, 0.8 * len(order) + 2)))
    sns.barplot(data=relevant_df, y='bin_value', x='mean', hue='identifier',
                order=order, hue_order=[RECS_NAME, SYNTH_NAME], palette=palette,
                errorbar=None, orient='h', ax=ax)

    for bar in ax.containers[0]:
        if bar is None:
            continue
        row = int(round(bar.get_y() + bar.get_height() / 2))   # which bin this bar sits in
        if 0 <= row < len(order) and recs_sample_sizes[row]:
            ax.annotate(recs_sample_sizes[row], xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
                        xytext=(4, 0), textcoords='offset points', va='center', fontsize=10)

    ax.set_xlim(0, ax.get_xlim()[1] * 1.08)  # leave room for the N= labels
    ax.set_xlabel('Mean Annual HVAC Electricity Use (kWh)')
    ax.set_ylabel(axis_label)
    ax.set_title(f"Mean yearly HVAC electricity use in EHP households\nby {axis_label}: RECS vs Digital Similar",
                 fontsize=14)
    ax.legend(title=None, loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)

    fig.savefig(plot_dir + col + '.png', dpi=300, bbox_inches='tight')
    plt.close(fig)



import geopandas as gpd
input_census_tracts_shape_file = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/tl_2026_51_tract'
input_large_virginia_cities_shape_file = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/VA_Cities_7825959152437092207.zip'


cities = gpd.read_file(input_large_virginia_cities_shape_file)
relevant_cities = ['Richmond', 'Fairfax', 'Norfolk', 'Roanoke']
cities = cities[cities['NAME'].isin(relevant_cities)]
#combined_df

combined_df['TOTAL_INPUT_W_PROPER_CALC_Sum']/=1000

tracts_gdf = gpd.read_file(input_census_tracts_shape_file)
points_gdf = gpd.GeoDataFrame(
    combined_df, 
    geometry=gpd.points_from_xy(combined_df['residence_longitude_y'], combined_df['residence_latitude_y']),
    crs="EPSG:4269" # crs for census shapefiles
)
if tracts_gdf.crs != points_gdf.crs:
    tracts_gdf = tracts_gdf.to_crs(points_gdf.crs)
if cities.crs != points_gdf.crs:
    cities = cities.to_crs(points_gdf.crs)

joined_gdf = gpd.sjoin(points_gdf, tracts_gdf, how='inner', predicate='within')
mean_kwh = joined_gdf.groupby('GEOID')['TOTAL_INPUT_W_PROPER_CALC_Sum'].mean().reset_index()


mapped_tracts = tracts_gdf.merge(mean_kwh, on='GEOID', how='left')
fig, ax = plt.subplots(1, 1, figsize=(14, 10))
mapped_tracts.plot(
    column='TOTAL_INPUT_W_PROPER_CALC_Sum',
    cmap='YlOrRd',
    scheme='NaturalBreaks',  # 8 Jenks
    k=8,
    legend=True,
    legend_kwds={
        'title': 'Annual HVAC Electricity Use (kWh)',
        'loc': 'upper left',
        'fmt': '{:.0f}',
        'title_fontsize': 20,
        'fontsize': 18,
    },
    missing_kwds={
        "color": "lightgrey",  
        "label": "No data"
    },
    ax=ax,
    edgecolor='black',
    linewidth=0.1
)

cities.plot(
    ax=ax, 
    facecolor='none',     
    edgecolor='darkred',   
    linewidth=1.5,         
    zorder=3              
)

for _, row in cities.iterrows():
    coords = row['geometry'].representative_point().coords[0]
    
    ax.annotate(
        text=row['NAME'], 
        xy=coords,
        xytext=(0, 0), 
        textcoords="offset points", 
        fontsize=10, 
        fontweight='bold',
        color='black',
        ha='center', 
        va='center',
        zorder=4,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.6)
    )
    x_sw, y_sw = -81.5, 37.0  # longitude, latitude

    ax.annotate(
        "Southwest Virginia",
        xy=(x_sw, y_sw),
        xytext=(0, 0), 
        textcoords="offset points", 
        fontsize=10, 
        fontweight='bold',
        color='black',
        ha='center', 
        va='center',
        zorder=4,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.6)
    )



ax.set_title('Mean Annual HVAC Electricity Use by Virginia Census Tracts (EHP Households)', fontsize=24, pad=15)
ax.axis('off')
plt.tight_layout()

plt.savefig('/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/virginia_energy_use_annual.png', dpi=300, bbox_inches='tight')
plt.show()
plt.close()


