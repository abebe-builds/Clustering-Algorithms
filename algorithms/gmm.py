
# Gaussian Mixture Model Clustering

import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

# Generate dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# Create Gaussian Mixture Model
model = GaussianMixture(
    n_components=3,
    random_state=42,
    n_init=10
)

# Fit model and predict clusters
model.fit(X)
labels = model.predict(X)

# Calculate cluster probabilities
probabilities = model.predict_proba(X)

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

plt.title("Gaussian Mixture Model Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.savefig("results/gmm_result.png", dpi=300)
plt.show()

# Display results
print("Number of clusters:", len(set(labels)))
print("Probability matrix shape:", probabilities.shape)
print("Silhouette Score:", round(score, 4))

print("\nGMM clustering completed successfully!")

