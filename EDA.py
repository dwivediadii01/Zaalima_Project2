import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# load cleaned dataset
data = pd.read_csv('shopping_behavior_updated.csv')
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
