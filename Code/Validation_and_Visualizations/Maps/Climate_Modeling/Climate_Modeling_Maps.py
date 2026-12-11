import pandas as pd
import geopandas as gpd
import seaborn as sns
import matplotlib.pyplot as plt
import mapclassify
input_large_virginia_cities_shape_file = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/VA_Cities_7825959152437092207.zip'
input_filepath = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/virginia_synthetic_households_full_results.csv'
input_census_tracts_shape_file = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/tl_2026_51_tract'
input_energy_modelling = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Yearly_aggregation/Yearly_HP_aggregated_climate_extended.csv'
#columns in input filepath: 'residence_longitude_x' 'residence_latitude_x' 'heatpump_pred_final' (aggregate mean of heatpump_pred_file)
cities = gpd.read_file(input_large_virginia_cities_shape_file)
print(cities.head())
relevant_cities = ['Richmond', 'Fairfax', 'Norfolk', 'Roanoke']
cities = cities[cities['NAME'].isin(relevant_cities)]





df = pd.read_csv(input_filepath)
energy_df = pd.read_csv(input_energy_modelling)


tracts_gdf = gpd.read_file(input_census_tracts_shape_file)
points_gdf = gpd.GeoDataFrame(
    df, 
    geometry=gpd.points_from_xy(df['residence_longitude'], df['residence_latitude']),
    crs="EPSG:4269" # crs for census shapefiles
)

if tracts_gdf.crs != points_gdf.crs:
    tracts_gdf = tracts_gdf.to_crs(points_gdf.crs)
if cities.crs != points_gdf.crs:
    cities = cities.to_crs(points_gdf.crs)

points_gdf = pd.merge(points_gdf, energy_df, left_on = 'hid', right_on = 'climate_key')
joined_gdf = gpd.sjoin(points_gdf, tracts_gdf, how='inner', predicate='within')


columns_to_plot = ['TOTAL_INPUT_W_PROPER_CALC_Sum_Hist', 'TOTAL_INPUT_W_PROPER_CALC_Sum_ssp585', 'TOTAL_INPUT_W_PROPER_CALC_Sum_ssp245']


tract_means_list = []
for col in columns_to_plot:
    mean_series = joined_gdf.groupby('GEOID')[col].mean()
    mean_series /= 1000 
    tract_means_list.append(mean_series)

all_mean_values = pd.concat(tract_means_list).dropna()

global_intervals = mapclassify.NaturalBreaks(all_mean_values, k=8)
global_bins = global_intervals.bins.tolist() # This fixes the color breaks permanently


for COL_TYPEE in columns_to_plot:
    scen = ''
    if 'Hist' in COL_TYPEE:
        scen = 'Baseline'
    if 'ssp585' in COL_TYPEE:
        scen = 'SSP-5 8.5'
    if 'ssp245' in COL_TYPEE:
        scen = 'SSP-2 4.5'
    
    
    
    mean_energy_use_baseline = joined_gdf.groupby('GEOID')[COL_TYPEE].mean().reset_index()
    mapped_tracts_baseline = tracts_gdf.merge(mean_energy_use_baseline, on='GEOID', how='left')
    mapped_tracts_baseline[COL_TYPEE]/=1000
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    mapped_tracts_baseline.plot(
        column=COL_TYPEE,
        cmap='YlOrRd',
        scheme='UserDefined',  # 8 Jenks
        classification_kwds={'bins': global_bins}, 
        legend=True,
        legend_kwds={
            'title': 'Annual Energy Use (kWh/Year)',
            'loc': 'upper left',
            'fmt': '{:.2f}',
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
    
    
    
    ax.set_title(f'Mean Heat Pump-Household HVAC Energy Use (Scenario: {scen})', fontsize=24, pad=15)
    ax.axis('off')
    plt.tight_layout()
    
    plt.savefig(f'/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/{COL_TYPEE}.png', dpi=300, bbox_inches='tight')
    plt.close()
    








import pandas as pd
import mapclassify
import matplotlib.pyplot as plt

other_col = 'TOTAL_INPUT_W_PROPER_CALC_Sum_Hist'
columns_to_plot = ['TOTAL_INPUT_W_PROPER_CALC_Sum_ssp585', 'TOTAL_INPUT_W_PROPER_CALC_Sum_ssp245']

other_col_mean_series = joined_gdf.groupby('GEOID')[other_col].mean() / 1000

tract_means_list = []
for col in columns_to_plot:
    mean_series = joined_gdf.groupby('GEOID')[col].mean() / 1000
    yearly_change_series = (mean_series - other_col_mean_series) / 30
    tract_means_list.append(yearly_change_series)

all_mean_values = pd.concat(tract_means_list).dropna()
global_intervals = mapclassify.NaturalBreaks(all_mean_values, k=8)
global_bins = global_intervals.bins.tolist()

baseline_lookup = other_col_mean_series.to_dict()

for COL_TYPEE in columns_to_plot:
    scen = ''
    if 'Hist' in COL_TYPEE:
        scen = 'Baseline'
    elif 'ssp585' in COL_TYPEE:
        scen = 'SSP-5 8.5'
    elif 'ssp245' in COL_TYPEE:
        scen = 'SSP-2 4.5'

    mean_energy_use = joined_gdf.groupby('GEOID')[COL_TYPEE].mean().reset_index()
    mapped_tracts = tracts_gdf.merge(mean_energy_use, on='GEOID', how='left')
    mapped_tracts[COL_TYPEE] /= 1000
    
    tract_baseline = mapped_tracts['GEOID'].map(baseline_lookup)
    
    mapped_tracts[COL_TYPEE] = (mapped_tracts[COL_TYPEE] - tract_baseline) / 30

    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    mapped_tracts.plot(
        column=COL_TYPEE,
        cmap='YlOrRd_r',
        scheme='UserDefined',
        classification_kwds={'bins': global_bins},
        legend=True,
        legend_kwds={
            'title': '$\Delta$ Energy Use($kWh/Year^2$)',
            'loc': 'upper left',
            'fmt': '{:.2f}',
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
        
    x_sw, y_sw = -81.5, 37.0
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
    
    ax.set_title(f'Mean Yearly Change in Heat Pump-Household Annual HVAC Energy Use\n(Scenario: {scen}) over 2020 to 2050', fontsize=24, pad=15)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/{COL_TYPEE}_range.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    
    
    
    
    
import os
import pandas as pd
import matplotlib.pyplot as plt
import mapclassify

input_folder = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/Climate_Modeling'
parquet_list = ['EnergyConsumption_parquet.parquet', 'EnergyConsumption_parquet_ssp_245.parquet', 'EnergyConsumption_parquet_ssp_585.parquet']
parquet_list = [os.path.join(input_folder, col) for col in parquet_list]

Baseline_DF = pd.read_parquet(parquet_list[0])
SSP245_DF = pd.read_parquet(parquet_list[1])
SSP585_DF = pd.read_parquet(parquet_list[2])

Baseline_DF = Baseline_DF[['climate_key', 'row_std_w']].rename(columns={'row_std_w': 'row_std_w_base'}).set_index('climate_key')
SSP245_DF = SSP245_DF[['climate_key', 'row_std_w']].rename(columns={'row_std_w': 'row_std_w_245'}).set_index('climate_key')
SSP585_DF = SSP585_DF[['climate_key', 'row_std_w']].rename(columns={'row_std_w': 'row_std_w_585'}).set_index('climate_key')

merged_df = pd.concat([Baseline_DF, SSP245_DF, SSP585_DF], axis=1).reset_index()

joined_gdf = pd.merge(joined_gdf, merged_df, on='climate_key')

tract_means_list = []
for col in ['row_std_w_base', 'row_std_w_245', 'row_std_w_585']:
    mean_series = joined_gdf.groupby('GEOID')[col].mean() / 1000
    tract_means_list.append(mean_series)

all_mean_values = pd.concat(tract_means_list).dropna()
global_intervals = mapclassify.NaturalBreaks(all_mean_values, k=8)
global_bins = global_intervals.bins.tolist()

for COL_TYPEE in ['row_std_w_base', 'row_std_w_245', 'row_std_w_585']:
    if 'base' in COL_TYPEE:
        scen = 'Baseline'
    elif '585' in COL_TYPEE:
        scen = 'SSP-5 8.5'
    elif '245' in COL_TYPEE:
        scen = 'SSP-2 4.5'

    std_energy_use = joined_gdf.groupby('GEOID')[COL_TYPEE].mean().reset_index()
    std_energy_use[COL_TYPEE] /= 1000  
    
    mapped_tracts = tracts_gdf.merge(std_energy_use, on='GEOID', how='left')
    
    if 'baseline_lookup' in globals():
        tract_baseline = mapped_tracts['GEOID'].map(baseline_lookup)

    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    
    mapped_tracts.plot(
        column=COL_TYPEE,
        cmap='YlOrRd',
        scheme='UserDefined',
        classification_kwds={'bins': global_bins},
        legend=True,
        legend_kwds={
            'title': r'$\sigma$ of Daily Energy Use ($kWh$)', 
            'loc': 'upper left',
            'fmt': '{:.2f}',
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
        
    x_sw, y_sw = -81.5, 37.0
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
    
    ax.set_title(f'Mean Household Standard Dev. of Daily HVAC Energy in Heat Pump-Households \n(Scenario: {scen})', fontsize=24, pad=15)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/{COL_TYPEE}_variance.png', dpi=300, bbox_inches='tight')
    plt.close()






#Heating seperated plot:



columns_to_plot = ['TOTAL_INPUT_W_PROPER_CALC_Sum_Hist', 'TOTAL_INPUT_W_PROPER_CALC_Sum_ssp585', 'TOTAL_INPUT_W_PROPER_CALC_Sum_ssp245']
BASE_PATH = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Aggregations'
FOLDER_PATHS = ['Monthly_heatpump_heating_ssp_585', 'Monthly_heatpump_heating_ssp_245', 'Monthly_heatpump_heating']
END_PATH = 'monthly_heatpump_heating.parquet'


# We basically need each of the folder paths as a column.

ssp_585 = pd.read_parquet(os.path.join(BASE_PATH, 'Monthly_heatpump_heating_ssp_585', END_PATH))
SSP_585_DF = ssp_585.groupby('climate_key')[['total_heating_kWh']].sum().rename(
    columns={'total_heating_kWh': 'total_heating_kWh_585'}
)

ssp_base = pd.read_parquet(os.path.join(BASE_PATH, 'Monthly_heatpump_heating', END_PATH))
SSP_BASELINE_DF = ssp_base.groupby('climate_key')[['total_heating_kWh']].sum().rename(
    columns={'total_heating_kWh': 'total_heating_kWh_base'}
)

ssp_245 = pd.read_parquet(os.path.join(BASE_PATH, 'Monthly_heatpump_heating_ssp_245', END_PATH))
SSP_245_DF = ssp_245.groupby('climate_key')[['total_heating_kWh']].sum().rename(
    columns={'total_heating_kWh': 'total_heating_kWh_245'}
)


MERGED = pd.concat([SSP_585_DF, SSP_BASELINE_DF, SSP_245_DF], axis = 1)
MERGED.reset_index(inplace = True)

joined_gdf= pd.merge(MERGED, joined_gdf, on = 'climate_key')

tract_means_list = []
columns_to_plot = ['total_heating_kWh_585','total_heating_kWh_245', 'total_heating_kWh_base']

for col in columns_to_plot:
    mean_series = joined_gdf.groupby('GEOID')[col].mean()
    tract_means_list.append(mean_series)

all_mean_values = pd.concat(tract_means_list).dropna()

global_intervals = mapclassify.NaturalBreaks(all_mean_values, k=8)
global_bins = global_intervals.bins.tolist() # This fixes the color breaks permanently
columns_to_plot = ['total_heating_kWh_585','total_heating_kWh_245', 'total_heating_kWh_base']


for COL_TYPEE in columns_to_plot:
    scen = ''
    if 'base' in COL_TYPEE:
        scen = 'Baseline'
    if '585' in COL_TYPEE:
        scen = 'SSP-5 8.5'
    if '245' in COL_TYPEE:
        scen = 'SSP-2 4.5'
    
    mean_energy_use_baseline = joined_gdf.groupby('GEOID')[COL_TYPEE].mean().reset_index()
    mapped_tracts_baseline = tracts_gdf.merge(mean_energy_use_baseline, on='GEOID', how='left')
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    mapped_tracts_baseline.plot(
        column=COL_TYPEE,
        cmap='YlOrRd',
        scheme='UserDefined',  # 8 Jenks
        classification_kwds={'bins': global_bins}, 
        legend=True,
        legend_kwds={
            'title': 'Annual Heating Energy Use (kWh/Year)',
            'loc': 'upper left',
            'fmt': '{:.2f}',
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
    
    
    
    ax.set_title(f'Mean Heat Pump-Household Heating Energy Use (Scenario: {scen})', fontsize=24, pad=15)
    ax.axis('off')
    plt.tight_layout()
    
    plt.savefig(f'/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/{COL_TYPEE}_heating.png', dpi=300, bbox_inches='tight')
    plt.close()
    
#Slope Graphs



other_col = 'total_heating_kWh_base'
columns_to_plot = ['total_heating_kWh_585', 'total_heating_kWh_245']
other_col_mean_series = joined_gdf.groupby('GEOID')[other_col].mean() 

tract_means_list = []
for col in columns_to_plot:
    mean_series = joined_gdf.groupby('GEOID')[col].mean() 
    yearly_change_series = (mean_series - other_col_mean_series) / 30
    tract_means_list.append(yearly_change_series)

all_mean_values = pd.concat(tract_means_list).dropna()
global_intervals = mapclassify.NaturalBreaks(all_mean_values, k=8)
global_bins = global_intervals.bins.tolist()

baseline_lookup = other_col_mean_series.to_dict()

for COL_TYPEE in columns_to_plot:
    scen = ''
    if 'base' in COL_TYPEE:
        scen = 'Baseline'
    elif '585' in COL_TYPEE:
        scen = 'SSP-5 8.5'
    elif '245' in COL_TYPEE:
        scen = 'SSP-2 4.5'

    mean_energy_use = joined_gdf.groupby('GEOID')[COL_TYPEE].mean().reset_index()
    mapped_tracts = tracts_gdf.merge(mean_energy_use, on='GEOID', how='left')

    tract_baseline = mapped_tracts['GEOID'].map(baseline_lookup)
    
    mapped_tracts[COL_TYPEE] = (mapped_tracts[COL_TYPEE] - tract_baseline) / 30

    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    mapped_tracts.plot(
        column=COL_TYPEE,
        cmap='YlOrRd_r',
        scheme='UserDefined',
        classification_kwds={'bins': global_bins},
        legend=True,
        legend_kwds={
            'title': '$\Delta$ Heating Use($kWh/Year^2$)',
            'loc': 'upper left',
            'fmt': '{:.2f}',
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
        
    x_sw, y_sw = -81.5, 37.0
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
    
    ax.set_title(f'Mean Yearly Change in Heat Pump-Household Annual Heating Energy Use\n(Scenario: {scen}) over 2020 to 2050', fontsize=24, pad=15)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/{COL_TYPEE}_Heating_range.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    
    
    
    
#COOLING GRAPHS


#columns_to_plot = ['TOTAL_INPUT_W_PROPER_CALC_Sum_Hist', 'TOTAL_INPUT_W_PROPER_CALC_Sum_ssp585', 'TOTAL_INPUT_W_PROPER_CALC_Sum_ssp245']


    
tract_means_list = []


joined_gdf['total_cooling_kWh_585'] = joined_gdf['TOTAL_INPUT_W_PROPER_CALC_Sum_ssp585'] / 1000 - joined_gdf['total_heating_kWh_585']
joined_gdf['total_cooling_kWh_245']=joined_gdf['TOTAL_INPUT_W_PROPER_CALC_Sum_ssp245'] / 1000 - joined_gdf['total_heating_kWh_245']
joined_gdf['total_cooling_kWh_base']=joined_gdf['TOTAL_INPUT_W_PROPER_CALC_Sum_Hist'] / 1000 - joined_gdf['total_heating_kWh_base']


columns_to_plot = ['total_cooling_kWh_585','total_cooling_kWh_245', 'total_cooling_kWh_base']

for col in columns_to_plot:
    mean_series = joined_gdf.groupby('GEOID')[col].mean()
    tract_means_list.append(mean_series)

all_mean_values = pd.concat(tract_means_list).dropna()

global_intervals = mapclassify.NaturalBreaks(all_mean_values, k=8)
global_bins = global_intervals.bins.tolist() # This fixes the color breaks permanently


for COL_TYPEE in columns_to_plot:
    scen = ''
    if 'base' in COL_TYPEE:
        scen = 'Baseline'
    if '585' in COL_TYPEE:
        scen = 'SSP-5 8.5'
    if '245' in COL_TYPEE:
        scen = 'SSP-2 4.5'
    
    mean_energy_use_baseline = joined_gdf.groupby('GEOID')[COL_TYPEE].mean().reset_index()
    mapped_tracts_baseline = tracts_gdf.merge(mean_energy_use_baseline, on='GEOID', how='left')
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    mapped_tracts_baseline.plot(
        column=COL_TYPEE,
        cmap='YlOrRd',
        scheme='UserDefined',  # 8 Jenks
        classification_kwds={'bins': global_bins}, 
        legend=True,
        legend_kwds={
            'title': 'Annual Cooling Energy Use (kWh/Year)',
            'loc': 'upper left',
            'fmt': '{:.2f}',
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
    
    
    
    ax.set_title(f'Mean Heat Pump-Household Cooling Energy Use (Scenario: {scen})', fontsize=24, pad=15)
    ax.axis('off')
    plt.tight_layout()
    
    plt.savefig(f'/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/{COL_TYPEE}_Cooling.png', dpi=300, bbox_inches='tight')
    plt.close()
    
#Slope Graphs



other_col = 'total_cooling_kWh_base'
columns_to_plot = ['total_cooling_kWh_585', 'total_cooling_kWh_245']
other_col_mean_series = joined_gdf.groupby('GEOID')[other_col].mean() 

tract_means_list = []
for col in columns_to_plot:
    mean_series = joined_gdf.groupby('GEOID')[col].mean() 
    yearly_change_series = (mean_series - other_col_mean_series) / 30
    tract_means_list.append(yearly_change_series)

all_mean_values = pd.concat(tract_means_list).dropna()
global_intervals = mapclassify.NaturalBreaks(all_mean_values, k=8)
global_bins = global_intervals.bins.tolist()

baseline_lookup = other_col_mean_series.to_dict()

for COL_TYPEE in columns_to_plot:
    scen = ''
    if 'base' in COL_TYPEE:
        scen = 'Baseline'
    elif '585' in COL_TYPEE:
        scen = 'SSP-5 8.5'
    elif '245' in COL_TYPEE:
        scen = 'SSP-2 4.5'

    mean_energy_use = joined_gdf.groupby('GEOID')[COL_TYPEE].mean().reset_index()
    mapped_tracts = tracts_gdf.merge(mean_energy_use, on='GEOID', how='left')

    tract_baseline = mapped_tracts['GEOID'].map(baseline_lookup)
    
    mapped_tracts[COL_TYPEE] = (mapped_tracts[COL_TYPEE] - tract_baseline) / 30

    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    mapped_tracts.plot(
        column=COL_TYPEE,
        cmap='YlOrRd',
        scheme='UserDefined',
        classification_kwds={'bins': global_bins},
        legend=True,
        legend_kwds={
            'title': '$\Delta$ Cooling Use($kWh/Year^2$)',
            'loc': 'upper left',
            'fmt': '{:.2f}',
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
        
    x_sw, y_sw = -81.5, 37.0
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
    
    ax.set_title(f'Mean Yearly Change in Heat Pump-Household Annual Cooling Energy Use\n(Scenario: {scen}) over 2020 to 2050', fontsize=24, pad=15)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/{COL_TYPEE}_Cooling_range.png', dpi=300, bbox_inches='tight')
    plt.close()
    

print(joined_gdf[[
    'TOTAL_INPUT_W_PROPER_CALC_Sum_Hist',
    'TOTAL_INPUT_W_PROPER_CALC_Sum_ssp585',
    'total_heating_kWh_base',
    'total_heating_kWh_585'
]].describe())

print("Total HVAC baseline (kWh):",
      joined_gdf['TOTAL_INPUT_W_PROPER_CALC_Sum_Hist'].mean())

print("Heating baseline (kWh):",
      joined_gdf['total_heating_kWh_base'].mean())

print("Total HVAC baseline converted (kWh):",
      (joined_gdf['TOTAL_INPUT_W_PROPER_CALC_Sum_Hist'] / 1000).mean())

print("Cooling baseline (kWh):",
      joined_gdf['total_cooling_kWh_base'].mean())

      
      