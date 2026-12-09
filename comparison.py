
# Comparative Analysis of Seven Clustering Algorithms

import numpy as np
import pandas as pd

from sklearn.datasets import make_blobs
from sklearn.cluster import (
    KMeans,
    AgglomerativeClustering,
    DBSCAN,
    HDBSCAN,
    SpectralClustering
)
from sklearn.mixture import GaussianMixture

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score
)

from sklearn.metrics import pairwise_distances


# Generate the same dataset for all algorithms
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)


# Simple K-Medoids implementation for comparison
def run_kmedoids(X, n_clusters=3, max_iter=100):

    rng = np.random.default_rng(42)

    medoids = rng.choice(
        len(X),
        size=n_clusters,
        replace=False
    )

    for _ in range(max_iter):

        distances = pairwise_distances(
            X,
            X[medoids]
        )

        labels = np.argmin(distances, axis=1)

        new_medoids = medoids.copy()

        for cluster in range(n_clusters):

            members = np.where(labels == cluster)[0]

            if len(members) == 0:
                continue

            distances_inside = pairwise_distances(
                X[members],
                X[members]
            )

            total_distances = distances_inside.sum(axis=1)

            new_medoids[cluster] = members[
                np.argmin(total_distances)
            ]

        if np.array_equal(medoids, new_medoids):
            break

        medoids = new_medoids

    distances = pairwise_distances(X, X[medoids])

    return np.argmin(distances, axis=1)


# Define all seven algorithms
algorithms = {

    "K-Means": KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    ),

    "K-Medoids": None,

    "Hierarchical": AgglomerativeClustering(
        n_clusters=3,
        linkage="ward"
    ),

    "DBSCAN": DBSCAN(
        eps=0.9,
        min_samples=5
    ),

    "HDBSCAN": HDBSCAN(
        min_cluster_size=10,
        min_samples=5
    ),

    "GMM": GaussianMixture(
        n_components=3,
        random_state=42,
        n_init=10
    ),

    "Spectral": SpectralClustering(
        n_clusters=3,
        affinity="nearest_neighbors",
        n_neighbors=10,
        assign_labels="kmeans",
        random_state=42
    )
}


# Store comparison results
results = []


# Run every algorithm
for name, model in algorithms.items():

    print("\nRunning:", name)

    if name == "K-Medoids":

        labels = run_kmedoids(X)

    elif name == "GMM":

        model.fit(X)
        labels = model.predict(X)

    else:

        labels = model.fit_predict(X)

    # Count clusters, excluding the noise label
    n_clusters = len(set(labels)) - (
        1 if -1 in labels else 0
    )

    n_noise = int(np.sum(labels == -1))

    # Prepare data for internal evaluation metrics
    mask = labels != -1

    X_evaluation = X[mask]
    labels_evaluation = labels[mask]

    # Calculate internal metrics only when valid
    if (
        len(set(labels_evaluation)) > 1
        and len(labels_evaluation) > len(set(labels_evaluation))
    ):

        silhouette = silhouette_score(
            X_evaluation,
            labels_evaluation
        )

        davies_bouldin = davies_bouldin_score(
            X_evaluation,
            labels_evaluation
        )

        calinski_harabasz = calinski_harabasz_score(
            X_evaluation,
            labels_evaluation
        )

    else:

        silhouette = np.nan
        davies_bouldin = np.nan
        calinski_harabasz = np.nan

    # Compare with original generated labels
    ari = adjusted_rand_score(y, labels)

    # Save algorithm results
    results.append({

        "Algorithm": name,
        "Number of Clusters": n_clusters,
        "Noise Points": n_noise,
        "Silhouette Score": silhouette,
        "Davies-Bouldin Index": davies_bouldin,
        "Calinski-Harabasz Index": calinski_harabasz,
        "Adjusted Rand Index": ari

    })

    print("Clusters:", n_clusters)
    print("Noise points:", n_noise)
    print("Silhouette Score:", silhouette)
    print("Adjusted Rand Index:", ari)


# Create comparison table
results_df = pd.DataFrame(results)

# Display results
print("\n" + "=" * 80)
print("CLUSTERING ALGORITHMS COMPARISON")
print("=" * 80)

print(results_df.round(4).to_string(index=False))

# Save results to CSV
results_df.to_csv(
    "results/clustering_comparison.csv",
    index=False
)

print("\nComparison saved to results/clustering_comparison.csv")
