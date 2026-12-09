
# Hierarchical Clustering Algorithm

import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

# Generate dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# Create hierarchical clustering model
model = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

# Perform clustering
labels = model.fit_predict(X)

# Calculate Silhouette Score
score = silhouette_score(X, labels)

# Create visualization
plt.figure(figsize=(8, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=40
)

plt.title("Agglomerative Hierarchical Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.savefig("results/hierarchical_result.png", dpi=300)
plt.show()

# Create dendrogram
linked = linkage(X, method="ward")

plt.figure(figsize=(12, 6))

dendrogram(
    linked,
    truncate_mode="lastp",
    p=20
)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points or Merged Clusters")
plt.ylabel("Distance")

plt.savefig("results/hierarchical_dendrogram.png", dpi=300)
plt.show()

# Display results
print("Number of clusters:", len(set(labels)))
print("Silhouette Score:", round(score, 4))
print("\nHierarchical clustering completed successfully!")
