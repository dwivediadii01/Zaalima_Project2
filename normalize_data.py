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

print("Data Scaling Completed Successfully!\n")
print("Scaled Feature Sample:")
print(data_scaled.head())
