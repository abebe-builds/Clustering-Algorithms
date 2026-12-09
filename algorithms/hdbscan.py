
# HDBSCAN Clustering Algorithm

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import HDBSCAN
from sklearn.metrics import silhouette_score

# Generate dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# Create HDBSCAN model
model = HDBSCAN(
    min_cluster_size=10,
    min_samples=5
)

# Perform clustering
labels = model.fit_predict(X)

# Count clusters and noise points
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = np.sum(labels == -1)

# Evaluate non-noise points
mask = labels != -1

if len(set(labels[mask])) > 1:
    score = silhouette_score(X[mask], labels[mask])
else:
    score = None

# Visualize results
plt.figure(figsize=(8, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=40
)

plt.title("HDBSCAN Clustering Results")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.savefig("results/hdbscan_result.png", dpi=300)
plt.show()

# Display results
print("Number of clusters:", n_clusters)
print("Number of noise points:", n_noise)

if score is not None:
    print("Silhouette Score:", round(score, 4))
else:
    print("Silhouette Score: Not available")

print("\nHDBSCAN clustering completed successfully!")
