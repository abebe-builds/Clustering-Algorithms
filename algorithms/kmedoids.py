
# K-Medoids Clustering Algorithm

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import pairwise_distances, silhouette_score


class KMedoids:

    def __init__(self, n_clusters=3, max_iter=100, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state

    def fit_predict(self, X):

        rng = np.random.default_rng(self.random_state)

        # Select initial medoids from actual data points
        medoid_indices = rng.choice(
            len(X),
            size=self.n_clusters,
            replace=False
        )

        for iteration in range(self.max_iter):

            # Calculate distances from every point to every medoid
            distances = pairwise_distances(
                X,
                X[medoid_indices]
            )

            # Assign points to their nearest medoid
            labels = np.argmin(distances, axis=1)

            new_medoid_indices = medoid_indices.copy()

            # Find the best medoid for each cluster
            for cluster in range(self.n_clusters):

                members = np.where(labels == cluster)[0]

                if len(members) == 0:
                    continue

                cluster_distances = pairwise_distances(
                    X[members],
                    X[members]
                )

                total_distances = cluster_distances.sum(axis=1)

                best_member = members[np.argmin(total_distances)]

                new_medoid_indices[cluster] = best_member

            # Stop when the medoids no longer change
            if np.array_equal(medoid_indices, new_medoid_indices):
                break

            medoid_indices = new_medoid_indices

        # Make final cluster assignments
        final_distances = pairwise_distances(
            X,
            X[medoid_indices]
        )

        labels = np.argmin(final_distances, axis=1)

        self.medoid_indices_ = medoid_indices
        self.medoid_points_ = X[medoid_indices]
        self.labels_ = labels

        return labels


# Generate dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# Create model
model = KMedoids(
    n_clusters=3,
    max_iter=100,
    random_state=42
)

# Train model
labels = model.fit_predict(X)

# Calculate Silhouette Score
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

plt.scatter(
    model.medoid_points_[:, 0],
    model.medoid_points_[:, 1],
    marker="X",
    s=200,
    color="red",
    label="Medoids"
)

plt.title("K-Medoids Clustering Results")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)

plt.savefig("results/kmedoids_result.png", dpi=300)
plt.show()

# Display results
print("Number of clusters:", len(np.unique(labels)))
print("Medoid coordinates:")
print(model.medoid_points_)
print("Silhouette Score:", round(score, 4))

print("\nK-Medoids clustering completed successfully!")
