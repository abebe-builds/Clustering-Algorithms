from sklearn.metrics import silhouette_score
# K-Means Clustering Algorithm

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# Generate the dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# Create the K-Means model
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Train the model and predict cluster labels
labels = kmeans.fit_predict(X)

# Get the cluster centers
centroids = kmeans.cluster_centers_

# Display the results
plt.figure(figsize=(8, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=40
)

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=200,
    color="red",
    label="Centroids"
)

plt.title("K-Means Clustering Results")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)

plt.show()

# Display information
print("Number of clusters:", len(set(labels)))
print("Cluster centers:")
print(centroids)

print("\nK-Means clustering completed successfully!")

# K-Means Clustering Algorithm

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# Generate the dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# Create the K-Means model
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Train the model and predict cluster labels
labels = kmeans.fit_predict(X)

# Get the cluster centers
centroids = kmeans.cluster_centers_

# Display the results
plt.figure(figsize=(8, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=40
)

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=200,
    color="red",
    label="Centroids"
)

plt.title("K-Means Clustering Results")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.savefig("results/kmeans_result.png", dpi=300)

plt.show()

# Display information
print("Number of clusters:", len(set(labels)))
print("Cluster centers:")
print(centroids)

print("\nK-Means clustering completed successfully!")
# Evaluate the clustering result
score = silhouette_score(X, labels)

print("Silhouette Score:", round(score, 4))
