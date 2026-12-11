import os
os.environ["OMP_NUM_THREADS"] = "10"  # Set to your number of available CPU cores


import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn import preprocessing
from sklearn.cluster import MiniBatchKMeans

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_score
swapna_path = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Swapna_results/swapna_files.csv'
synthetic_path = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/ResStock/kmeans/twin_sample_daily_profiles_est.csv'

#This script is a kmeans analysis to compare the load shape between swapna_path and synthetic_path

hr_columns_SEUP = [f"hvac_kwh_{i}" for i in np.arange(1,25)]
hr_columns_MY = [f'hour_{i}' for i in range(24)]

swapna_df = pd.read_csv(swapna_path, usecols = hr_columns_SEUP)
swapna_df['label_df'] = 'Energy Model 1'

my_df = pd.read_csv(synthetic_path, usecols = hr_columns_MY)
my_df['label_df'] = 'Energy Model 2'
my_df[hr_columns_MY] = my_df[hr_columns_MY] / 1000 #Convert W to KW

my_df[hr_columns_MY].to_csv('/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Swapna_results/Swapna_Kmeans/my_df.csv', index = False)



#Stack the files on top of each other
my_dict = dict(zip(hr_columns_SEUP, hr_columns_MY))
swapna_df = swapna_df.rename(columns = my_dict)

swapna_df = swapna_df.sample(n = 1000000)

swapna_df[hr_columns_MY].to_csv('/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Swapna_results/Swapna_Kmeans/swapna_df.csv', index = False)

"""

start_idx = len(swapna_df)

total_df = pd.concat([swapna_df, my_df])
total_df_array = total_df[hr_columns_MY].to_numpy()


total_df_array_scaled = preprocessing.normalize(total_df_array, axis=1, norm = 'l1') #sums to 1 and uses l1 norm

my_df_array_scaled = total_df_array_scaled[start_idx:]


costs_my_df = []
silhouettes_my_df = []
#Find number of clusters by cost/silhouette for Kmeans on my dataset

for n in np.arange(2, 25):
    kmeans = KMeans(n_clusters=n, init='k-means++', random_state=100)
    labels = kmeans.fit_predict(my_df_array_scaled)
    score = silhouette_score(my_df_array_scaled, labels, metric='euclidean', sample_size= 1000)
    costs.append(kmeans.inertia_)
    costs.append(score)
    print(f"Num of clusters is {n}, and the cost is {kmeans.inertia_}, the silhouette score is {score}")


optimal_n = 10
kmeans = MiniBatchKMeans(n_clusters=optimal_n, init='k-means++', random_state=100, batch_size = 3000)
labels = kmeans.fit_predict(total_df_array_scaled)
score = silhouette_score(total_df_array_scaled, labels, metric='euclidean', sample_size= 1000)
print(f"Num of clusters is {optimal_n}, and the cost is {kmeans.inertia_}, the silhouette score is {score}")




#Intialize PCA Representations

from sklearn.decomposition import PCA
pca = PCA(n_components=2) 
X_pca = pca.fit_transform(total_df_array_scaled)
pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
pca_df['label_df'] = total_df['label_df'].values
pca_df['cluster'] = labels.astype(str)


#Make PCA Plot with both datasets colored


plt.figure(figsize=(10, 6))


sns.scatterplot(
    data=pca_df, x='PC1', y='PC2', hue='label_df', alpha=0.6, s=30
)
plt.title('PCA Plot colored by Dataset')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')

plt.legend(title='Dataset')
plt.tight_layout()
plt.savefig('/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Swapna_results/Swapna_Kmeans/dataset_colored.png')




#Make PCA plot with clusters colored
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=pca_df,
    x='PC1',
    y='PC2',
    hue='cluster',
    palette='tab10',
    alpha=0.6,
    s=30,
)
plt.title('PCA Plot colored by K-Means Clusters')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Swapna_results/Swapna_Kmeans/PCAClusterPlot.png')


summary_df = pd.DataFrame({
    'Dataset': total_df['label_df'].values,
    'Cluster': labels
})

# print proportions within each dataset
print("Cluster Proportions within each Dataset")
proportions_table = pd.crosstab(summary_df['Cluster'], summary_df['Dataset'], normalize='columns') * 100
print(proportions_table.round(2))
"""







