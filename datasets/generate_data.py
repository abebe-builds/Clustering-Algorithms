
# Generate a sample dataset for clustering

import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

# Generate sample data containing three natural groups
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)
# Display basic information about the dataset
print("Dataset shape:", X.shape)
print("Number of data points:", len(X))
print("Number of features:", X.shape[1])
print("Original groups:", len(set(y)))

print("\nFirst five data points:")
print(X[:5])
# Display the dataset
plt.figure(figsize=(8, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    s=40
)

plt.title("Sample Dataset for Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.show()
