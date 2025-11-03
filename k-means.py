import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

#  Load your cleaned dataset
data = pd.read_csv('shopping_behavior_updated.csv')

#  Select relevant numerical features for clustering
features = ['Age', 'Purchase Amount (USD)', 'Previous Purchases']
X = data[features]

#  Scale the features
scaler = StandardScaler()
data_scaled = scaler.fit_transform(X)

#  Initialize K-Means with a chosen number of clusters (start with 3)
kmeans = KMeans(n_clusters=3, random_state=42)

#  Fit the model and predict cluster labels
clusters = kmeans.fit_predict(data_scaled)

#  Add cluster labels to the original dataset
data['Cluster'] = clusters

#  Display the first few rows with cluster labels
print(" K-Means Clustering Applied Successfully!\n")
print(" Sample Data with Cluster Labels:\n")
print(data.head())
