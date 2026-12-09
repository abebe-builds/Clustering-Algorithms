
# Spectral Clustering Algorithm

import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import SpectralClustering
from sklearn.metrics import silhouette_score

# Generate dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# Create Spectral Clustering model
model = SpectralClustering(
    n_clusters=3,
    affinity="nearest_neighbors",
    n_neighbors=10,
    assign_labels="kmeans",
    random_state=42
)

# Perform clustering
labels = model.fit_predict(X)

# Evaluate clustering
score = silhouette_score(X, labels)

# Visualize results
plt.figure(figsize=(8, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=40
)

plt.title("Spectral Clustering Results")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.savefig("results/spectral_result.png", dpi=300)
plt.show()

# Display results
print("Number of clusters:", len(set(labels)))
print("Silhouette Score:", round(score, 4))

print("\nSpectral clustering completed successfully!")
