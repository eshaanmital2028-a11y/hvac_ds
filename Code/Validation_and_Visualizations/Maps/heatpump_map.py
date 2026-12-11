import pandas as pd
import geopandas as gpd
import seaborn as sns
import matplotlib.pyplot as plt
input_large_virginia_cities_shape_file = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/VA_Cities_7825959152437092207.zip'
input_filepath = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/virginia_synthetic_households_full_results.csv'
input_census_tracts_shape_file = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/tl_2026_51_tract'

#columns in input filepath: 'residence_longitude_x' 'residence_latitude_x' 'heatpump_pred_final' (aggregate mean of heatpump_pred_file)
cities = gpd.read_file(input_large_virginia_cities_shape_file)
print(cities.head())
relevant_cities = ['Richmond', 'Fairfax', 'Norfolk', 'Roanoke']
cities = cities[cities['NAME'].isin(relevant_cities)]





df = pd.read_csv(input_filepath)


print(f"The proportion of heat pump adoptors in the state of virginia is {df['heatpump_pred_final'].mean()}")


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



joined_gdf = gpd.sjoin(points_gdf, tracts_gdf, how='inner', predicate='within')
mean_adoption = joined_gdf.groupby('GEOID')['heatpump_pred_final'].mean().reset_index()
mapped_tracts = tracts_gdf.merge(mean_adoption, on='GEOID', how='left')
fig, ax = plt.subplots(1, 1, figsize=(14, 10))
mapped_tracts.plot(
    column='heatpump_pred_final',
    cmap='YlGnBu',
    scheme='NaturalBreaks',  # 8 Jenks
    k=8,
    legend=True,
    legend_kwds={
        'title': 'Mean Heat Pump Adoption',
        'loc': 'upper left',
        'fmt': '{:.4f}',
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



ax.set_title('Mean Heat Pump Adoption by Virginia Census Tracts', fontsize=24, pad=15)
ax.axis('off')
plt.tight_layout()

plt.savefig('/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/virginia_heatpump_adoption.png', dpi=300, bbox_inches='tight')
plt.close()
