# K-Means Clustering for Room Cleaning Robot

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# ---------------- DATASET ----------------
# Features:
# Dust_Level (0-100), Foot_Traffic (0-50), Cleaning_Frequency (times/day)

data = {
    'Dust_Level': [10, 50, 30, 80, 90, 20, 15, 70, 60, 25],
    'Foot_Traffic': [5, 20, 15, 30, 35, 10, 8, 25, 22, 12],
    'Cleaning_Frequency': [1, 3, 2, 4, 5, 1, 1, 3, 3, 2]
}

df = pd.DataFrame(data)

# ---------------- ELBOW METHOD ----------------
wcss = []  # Within-cluster sum of squares

for k in range(1, 6):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(df)
    wcss.append(kmeans.inertia_)

# Plot Elbow Graph
plt.figure()
plt.plot(range(1, 6), wcss, marker='o')
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.show()

# ---------------- APPLY K-MEANS ----------------
optimal_k = 3  # Based on elbow graph
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(df)

# ---------------- RESULTS ----------------
print("Clustered Data:\n")
print(df)

# ---------------- INTERPRET CLUSTERS ----------------
print("\nCluster Interpretation:")
for i in range(optimal_k):
    cluster_data = df[df['Cluster'] == i]
    print(f"\nCluster {i}:")
    print(cluster_data)

# ---------------- VISUALIZATION ----------------
plt.figure()
plt.scatter(df['Dust_Level'], df['Foot_Traffic'], c=df['Cluster'])
plt.xlabel("Dust Level")
plt.ylabel("Foot Traffic")
plt.title("Room Segmentation (Clusters)")
plt.show()