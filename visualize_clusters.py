from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv('shopping_behavior_updated.csv')

# Select relevant numeric features
features = ['Age', 'Purchase Amount (USD)', 'Previous Purchases']
X = data[features]

# Scale data
scaler = StandardScaler()
data_scaled = scaler.fit_transform(X)

# Apply K-Means
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(data_scaled)

# Add cluster labels to data
data['Cluster'] = clusters

# Reduce dimensions for visualization
pca = PCA(n_components=2)
principal_components = pca.fit_transform(data_scaled)

# Create scatter plot
plt.figure(figsize=(8,6))
plt.scatter(
    principal_components[:, 0],
    principal_components[:, 1],
    c=data['Cluster'],
    cmap='viridis',
    s=50,
    alpha=0.7
)

plt.title('Customer Segments Visualization')
plt.xlabel('PCA 1')
plt.ylabel('PCA 2')
plt.grid(True)
plt.show()

print("Cluster visualization completed successfully!")
