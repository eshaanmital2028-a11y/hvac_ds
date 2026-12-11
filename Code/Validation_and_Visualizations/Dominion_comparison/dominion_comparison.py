import pandas as pd
import numpy as np
import os
input_dir_dom = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Dominion_comparison'
dominion_daily = pd.read_csv(os.path.join(input_dir_dom, 'dom_zone_jan2020_daily.csv'))
dominion_hourly =  pd.read_csv(os.path.join(input_dir_dom, 'dom_zone_jan2020_hourly.csv'))
jan_df = pd.read_parquet('/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Aggregations/January_hourly/january_2020_hourly_load.parquet', columns=['system', 'fips', 'climate_key', 'date', 'daily_kWh'])
print(jan_df.head(10))


daily_kwh = jan_df.groupby('date', as_index=False)['daily_kWh'].sum()
print(daily_kwh.head(10))
sum_daily_kwh = daily_kwh['daily_kWh'].sum()
daily_kwh['daily_kwh_normalized_DIG_SIM'] = daily_kwh['daily_kWh'] / sum_daily_kwh


dominion_daily['date'] = pd.to_datetime(dominion_daily['date'])

merged = pd.merge(daily_kwh, dominion_daily, on = 'date')

print(merged.head(50))

#daily_kwh_normalized_DIG_SIM
#daily_total_l1_normalized

import seaborn as sns
import matplotlib.pyplot as plt

plt.subplots(figsize=(15,8))
plt.rcParams.update({'font.size': 20})

sns.lineplot(data = merged, x = 'date', y='daily_kwh_normalized_DIG_SIM', label = "Digital Similar",marker = 'o')
sns.lineplot(data=merged, x='date', y='daily_total_l1_normalized', label = "Dominion", marker = 's')
plt.ylabel('L1 Normalized Load', fontsize= 20)
plt.xlabel('Date (Jan 2020)', fontsize=20)
plt.title("Aggregated Dominion vs Digital Similar HVAC Normalized Load")
plt.savefig(os.path.join(input_dir_dom, 'dom_daily.png'), dpi = 300)

X = merged[['daily_kwh_normalized_DIG_SIM']].values
y = merged['daily_total_l1_normalized'].values
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

model = LinearRegression() #no y-intercept, go from origin
model.fit(X,y)
slope = model.coef_[0]
y_intercept = model.intercept_
y_pred = model.predict(X)
r_squared = r2_score(y, y_pred)



plt.figure(figsize=(12, 8))


plt.scatter(merged['daily_kwh_normalized_DIG_SIM'], merged['daily_total_l1_normalized'], color='blue', alpha=0.6, label='Days (Jan 2020)',)


x_range = np.linspace(0, merged['daily_kwh_normalized_DIG_SIM'].max(), 100).reshape(-1 ,1) #create 100 evenly spaced numbers between 0 and my numbers max
y_range_pred = model.predict(x_range)
plt.plot(x_range, y_range_pred, color='red', linestyle='--', linewidth=2, 
         label=f'Fit: y = {slope:.3f}x + {y_intercept:.3f}\n$R^2$ = {r_squared:.3f}')
plt.axhline(0, color='black',linewidth=0.5, alpha=0.5)
plt.axvline(0, color='black',linewidth=0.5, alpha=0.5)
#plt.xlim(left=0) 
#plt.ylim(bottom=0)
plt.xlabel('Digital Similar L1 Normalized Daily HVAC Load')
plt.ylabel('Dominion L1 Normalized Load')
plt.title('Aggregated Dominion vs Digital Similar HVAC Normalized Load')
plt.legend(loc='lower left')
plt.savefig(os.path.join(input_dir_dom, 'dom_scatter.png'), dpi = 300)