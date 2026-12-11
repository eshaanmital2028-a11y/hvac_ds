import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os
input = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/generalized_kmeans_neea.csv'
output_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Coverage_Closeness'
plt.rc('font', size=17)

sns.set_style("whitegrid")

input_df = pd.read_csv(input)
#dataframe_order_adjusted, n_clusters. closeness, coverage
fig, ax = plt.subplots(figsize=(9, 6))

input_df['dataframe_order_adjusted'] = np.where(input_df['dataframe_order'] == 'DataFrame B onto K-Means A', ' NEEA on K-Means Clusters from Synthetic Population', 'Synthetic Population on K-Means Clusters from NEEA')



sns.lineplot(data = input_df, x = 'n_clusters', y = 'closeness', ax = ax, hue = 'dataframe_order_adjusted', marker = 'o')
plt.legend(title = 'Dataframe Order', loc = 'lower left')
plt.ylim(0,1.05)
ax.set(xlabel="Number of Clusters",
    ylabel="Closeness", 
)

plt.xticks(np.arange(2, 21, 1))
plt.title("Closeness by Number of Clusters for NEEA Data", fontsize = 20)

plt.tight_layout()

plt.savefig(os.path.join(output_dir, 'closeness.png'), dpi = 300)
plt.close()
fig, ax = plt.subplots(figsize=(9, 6))

sns.lineplot(data = input_df, x = 'n_clusters', y = 'coverage', ax = ax, hue = 'dataframe_order_adjusted', marker = 'o')
plt.legend(title = 'Dataframe Order', loc = 'lower left')
plt.ylim(0,1.05)
ax.set(xlabel="Number of Clusters",
    ylabel="Coverage", 
)

plt.xticks(np.arange(2, 21, 1))
plt.title("Coverage by Number of Clusters for NEEA Data", fontsize = 20)
sns.set_style("whitegrid")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'coverage.png'), dpi = 300)
plt.close()



