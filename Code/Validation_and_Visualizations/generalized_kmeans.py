import os
cpus_per_task = os.environ.get("SLURM_CPUS_PER_TASK")
#Dataset A if parquet is sampled, dataset B is not sampled
os.environ["OMP_NUM_THREADS"] = cpus_per_task  # Set to your number of available CPU cores
cpus_per_task = int(cpus_per_task)

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn import preprocessing
from sklearn.cluster import MiniBatchKMeans
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import euclidean
from scipy.spatial.distance import jensenshannon
import sys
import random
import pyarrow.parquet as pq
import duckdb

path_A = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Swapna_results/Swapna_Kmeans/my_df.csv'
path_B = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Swapna_results/Swapna_Kmeans/swapna_df.csv'
output_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations'
output_file = 'Kmeans_results.csv'

script_name = sys.argv[0]
path_A = sys.argv[1]
path_B = sys.argv[2]
output_file = sys.argv[3]




hr_columns_MY = [f'hour_{i}' for i in range(24)]
seed = 100

#This script will give the coverage and closeness for putting samples from B onto K-Means made of samples from A and vice-versa


def normalize_timeseries(X):
    #X is a dataframe
    normalized_array = preprocessing.normalize(X, axis=1, norm = 'l1') #sums to 1 and uses l1 norm
    return pd.DataFrame(normalized_array, index=X.index, columns=X.columns)

def kmeans_function(n_clusters, kmeans_df, other_df):
    kmeans_batch = MiniBatchKMeans(n_clusters = n_clusters, init = 'k-means++', random_state = 100, batch_size = cpus_per_task * 250 )
    labels = kmeans_batch.fit_predict(kmeans_df)
    cost = kmeans_batch.inertia_
    
    
        
    sampled_df = kmeans_df.sample(n=1000, random_state=100)
    sampled_labels = labels[sampled_df.index]
    sil_score = silhouette_score(sampled_df, sampled_labels, metric='euclidean')
        
        
    
    print(f"Num of clusters is {n_clusters}, and the cost is {cost}, the silhouette score is {sil_score}", flush = True)
    labels_other = kmeans_batch.predict(other_df)
    #labels_other = kmeans_batch.predict(other_df.astype("float64"))

    unique_labels = np.unique(labels)
    unique_labels_other = np.unique(labels_other)
    
    coverage = len(unique_labels_other) / len(unique_labels)
    print(f"The coverage is {coverage}", flush =True)
    
    distances_kmeans_df = kmeans_batch.transform(kmeans_df)
    assigned_distances_kmeans_df = distances_kmeans_df[np.arange(len(distances_kmeans_df)), labels]
    distances_other_df = kmeans_batch.transform(other_df)
    assigned_distances_other_df = distances_other_df[np.arange(len(distances_other_df)), labels_other]
    
    closeness = hellinger_distance(assigned_distances_kmeans_df, assigned_distances_other_df)
    print(f"The closeness is {closeness}", flush = True)
    
    
    
    
    
    return coverage, closeness, cost, sil_score, n_clusters
    
def hellinger_distance(A,B, n_bins = 10):
    #A is main dataset that we make the bins out of
    counts_A, bin_edges = np.histogram(A, bins=n_bins)
    counts_B, _ = np.histogram(B, bins=bin_edges)
    
    sum_A = np.sum(counts_A)
    sum_B = np.sum(counts_B)
    prob_dist_A = counts_A / sum_A if sum_A > 0 else np.zeros_like(counts_A)
    prob_dist_B = counts_B / sum_B if sum_B > 0 else np.zeros_like(counts_B)

    sqrt_diff = np.sqrt(prob_dist_A) - np.sqrt(prob_dist_B)
    distance = (1 / np.sqrt(2)) * np.sqrt(np.sum(sqrt_diff ** 2))
    
    

    
    
    return distance
    
    
def jenson_shannon(A, B, n_bins=100):
    p = A[hr_columns_MY].sum(axis=1)
    q = B[hr_columns_MY].sum(axis=1)
    
    min_val = min(p.min(), q.min())
    max_val = max(p.max(), q.max())
    bin_edges = np.linspace(min_val, max_val, n_bins + 1)
    
    counts_p, _ = np.histogram(p, bins=bin_edges)
    counts_q, _ = np.histogram(q, bins=bin_edges)
    
    sum_p = np.sum(counts_p)
    sum_q = np.sum(counts_q)
    
    prob_dist_p = counts_p / sum_p if sum_p > 0 else np.zeros_like(counts_p)
    prob_dist_q = counts_q / sum_q if sum_q > 0 else np.zeros_like(counts_q)
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Helvetica']

    sns.kdeplot(
        p / 1000,
        label="Digital Similar",
        fill=True,
        color="red",
        alpha=0.3,
        common_norm=False,
        cut = 0,
        gridsize = 1000
    )
    
    sns.kdeplot(
        q / 1000,
        label="NEEA",
        fill=True,
        color="blue",
        alpha=0.3,
        common_norm=False,
        cut = 0,
        gridsize = 1000

    )    
    plt.xlim(0, 100)

    plt.title("Distribution of HVAC Usage Values", fontsize = 21)
    plt.xlabel("Daily HVAC Consumption (kWh)", fontsize = 21)
    plt.ylabel("Density", fontsize = 21)
    plt.xticks(fontsize = 20)
    plt.yticks(fontsize = 20)
    plt.legend(prop={'size': 20})
    plt.tight_layout()
    plt.savefig('/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Neea_vs_ours.png', dpi = 300)
    
    
    return jensenshannon(prob_dist_p, prob_dist_q)
    


def main():
    
    if path_A.endswith('.csv'):
        A = pd.read_csv(path_A)
        
    if path_A.endswith('.parquet'):
        #A = pd.read_parquet(path_A)
        A = duckdb.query(
            f"SELECT * FROM read_parquet('{path_A}') USING SAMPLE 1% (BERNOULLI)"
        ).to_df()

    
    if path_B.endswith('.csv'):
        B = pd.read_csv(path_B)
    if path_B.endswith('.parquet'):
        B = pd.read_parquet(path_B)
    B = B.dropna().reset_index()
    B = B * 1000 #the df is not in wh
    #for i in range(24):
    #    B[f'hour_{i}'] = B[f'hvac_kwh_{i+1}']
    results_df = pd.DataFrame(columns = ['coverage', 'closeness','cost','silhouette_score','n_clusters','dataframe_order'])
    
    print(f"Jenson Shannon is {jenson_shannon(A, B)}", flush = True)

    
    A = normalize_timeseries(A[hr_columns_MY]).astype("float64")
    B = normalize_timeseries(B[hr_columns_MY]).astype("float64")  
    
    for n in range(2, 21):
        coverage, closeness, cost, sil_score, n_clusters = kmeans_function(n, A, B)
        results_df.loc[len(results_df)] = [coverage, closeness, cost, sil_score, n_clusters, 'DataFrame B onto K-Means A']
        
        coverage, closeness, cost, sil_score, n_clusters = kmeans_function(n, B, A)
        results_df.loc[len(results_df)] = [coverage, closeness, cost, sil_score, n_clusters, 'DataFrame A onto K-Means B']
    results_df.to_csv(os.path.join(output_dir, output_file))
    


if __name__ == '__main__':
    main()



