# STEP 1: DATA COLLECTION 

# Import necessary libraries
import pandas as pd
# Load the dataset
data = pd.read_csv('shopping_behavior_updated.csv')

# Display the first five rows of the dataset
print("First five rows of the dataset:", data.head())

#Display dataset information
print("\nDataset Information:", data.info())

#check number of rows and columns
print("\nDataset Shape (rows, columns):", data.shape)

#check for missing values
print("\nMissing Values in Each Column:\n", data.isnull().sum())


# STEP 2: DATA CLEANING 

import numpy as pd
from sklearn.preprocessing import LabelEncoder

# Remove duplicate rows
data.drop_duplicates(inplace=True)
# Handle missing values 
# For numerical columns
num_cols = data.select_dtypes(include=['int64', 'float64']).columns
for col in num_cols:
    data[col] = data[col].fillna(data[col].median())
# For categorical columns
cat_cols = data.select_dtypes(include=['object']).columns
for col in cat_cols:
    data[col] = data[col].fillna(data[col].mode()[0])
# Convert incorrect data types (if any)
data['Age'] = data['Age'].astype(int)
# Encode categorical variables
le = LabelEncoder()
encode_cols = ['Gender', 'Subscription Status', 'Shipping Type',
               'Discount Applied', 'Promo Code Used', 'Payment Method',
               'Frequency of Purchases']

for col in encode_cols:
    if col in data.columns:
        data[col] = le.fit_transform(data[col])
# Verify data cleaning steps
print("\nData cleaned successfully!")
print("\nRemaining Duplicates:", data.duplicated().sum())
print("\nMissing Values:\n", data.isnull().sum())
print("\nData Types:\n", data.dtypes.head())
# Display first five rows of cleaned data
print("\nFirst five rows of cleaned data:\n", data.head())

# STEP 3: EXPLORATORY DATA ANALYSIS(EDA) 

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# Histogram of Age
sns.histplot(data['Age'], kde=True, color='skyblue')
plt.title('Distribution of Customer Age')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()
# Correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(data.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# -----------------------------------------
# Step 4: Normalize / Scale Data
# -----------------------------------------

import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load cleaned dataset
data = pd.read_csv('shopping_behavior_updated.csv')

# Select features for clustering (you can adjust as needed)
features = ['Age', 'Purchase Amount (USD)', 'Review Rating', 'Previous Purchases']

# Create a scaler object
scaler = StandardScaler()

# Fit and transform the selected features
data_scaled = scaler.fit_transform(data[features])

# Convert scaled data back to a DataFrame (for easy viewing)
data_scaled = pd.DataFrame(data_scaled, columns=features)

print("✅ Data Scaling Completed Successfully!\n")
print("📋 Scaled Feature Sample:")
print(data_scaled.head())

# Step 5: Apply K-Means Clustering

from sklearn.cluster import KMeans
import pandas as pd

# Initialize K-Means with a chosen number of clusters (start with 3)
kmeans = KMeans(n_clusters=3, random_state=42)

# Fit the model and predict cluster labels
clusters = kmeans.fit_predict(data_scaled)

# Add cluster labels to the original dataset
data['Cluster'] = clusters

# Display the first few rows with cluster labels
print("✅ K-Means Clustering Applied Successfully!")
print("\n📋 Sample Data with Cluster Labels:")
print(data.head())
# -----------------------------------------
# Step 6: Determine Optimal Number of Clusters
# -----------------------------------------

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# Range of possible cluster numbers
inertia = []
sil_scores = []
K = range(2, 11)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(data_scaled)
    
    # Append inertia (Elbow Method)
    inertia.append(kmeans.inertia_)
    
    # Append Silhouette Score
    sil_scores.append(silhouette_score(data_scaled, labels))

# -------------------------------
# 📉 Elbow Method Plot
# -------------------------------
plt.figure(figsize=(8,5))
plt.plot(K, inertia, marker='o', linestyle='-', color='blue')
plt.title('Elbow Method: Optimal Number of Clusters')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.grid(True)
plt.show()

# -------------------------------
# 📈 Silhouette Score Plot
# -------------------------------
plt.figure(figsize=(8,5))
plt.plot(K, sil_scores, marker='o', linestyle='-', color='red')
plt.title('Silhouette Score for Different k Values')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.grid(True)
plt.show()

print("✅ Optimal Cluster Evaluation Completed!")


# Step 7: Visualize Clusters

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Reduce data dimensions to 2D using PCA for visualization
pca = PCA(n_components=2)
principal_components = pca.fit_transform(data_scaled)

# Create a scatter plot for visualizing clusters
plt.figure(figsize=(8,6))
plt.scatter(
    principal_components[:, 0],
    principal_components[:, 1],
    c=data['Cluster'],
    cmap='viridis',
    s=50,
    alpha=0.7
)

plt.title('Customer Segments Visualization (PCA)')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.grid(True)
plt.show()

print("✅ Cluster visualization completed successfully!")


# Step 8: Profile Each Cluster
cluster_profile = data.groupby('Cluster').mean(numeric_only=True)

print("📊 Cluster Profile (Averages):")
print(cluster_profile)

# Optional: Count of customers in each cluster
cluster_counts = data['Cluster'].value_counts()
print("\n👥 Number of Customers in Each Cluster:")
print(cluster_counts)

#Visualize cluster profiles
import matplotlib.pyplot as plt

cluster_profile.plot(kind='bar', figsize=(10, 6))
plt.title('Customer Cluster Profiles')
plt.xlabel('Cluster')
plt.ylabel('Average Value')
plt.legend(title='Features', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()
