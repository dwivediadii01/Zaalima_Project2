import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# Load the cleaned dataset
data = pd.read_csv('shopping_behavior_updated.csv')

# Select numerical features for clustering
features = ['Age', 'Purchase Amount (USD)', 'Previous Purchases']
X = data[features]

# Scale the data
scaler = StandardScaler()
data_scaled = scaler.fit_transform(X)

# Range of possible cluster numbers
inertia = []
sil_scores = []
K = range(2, 11)

# Compute inertia and silhouette for each K
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(data_scaled)
    
    inertia.append(kmeans.inertia_)  # Elbow method
    sil_scores.append(silhouette_score(data_scaled, labels))  # Silhouette score

# Elbow Method Plot
plt.figure(figsize=(8,5))
plt.plot(K, inertia, marker='o', linestyle='-', color='blue')
plt.title('Elbow Method: Optimal Number of Clusters')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.grid(True)
plt.show()

# Silhouette Score Plot (optional)
plt.figure(figsize=(8,5))
plt.plot(K, sil_scores, marker='s', linestyle='--', color='green')
plt.title('Silhouette Score vs Number of Clusters')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.grid(True)
plt.show()
