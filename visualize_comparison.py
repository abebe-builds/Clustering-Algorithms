
# Visualize Clustering Algorithm Comparison

import pandas as pd
import matplotlib.pyplot as plt

# Read comparison results
data = pd.read_csv(
    "results/clustering_comparison.csv"
)

# Plot Silhouette Scores
plt.figure(figsize=(10, 6))

plt.bar(
    data["Algorithm"],
    data["Silhouette Score"]
)

plt.title("Silhouette Score Comparison")
plt.xlabel("Clustering Algorithm")
plt.ylabel("Silhouette Score")

plt.xticks(rotation=30)
plt.grid(axis="y")

plt.tight_layout()

plt.savefig(
    "results/silhouette_comparison.png",
    dpi=300
)

plt.show()


# Plot Adjusted Rand Index
plt.figure(figsize=(10, 6))

plt.bar(
    data["Algorithm"],
    data["Adjusted Rand Index"]
)

plt.title("Adjusted Rand Index Comparison")
plt.xlabel("Clustering Algorithm")
plt.ylabel("Adjusted Rand Index")

plt.xticks(rotation=30)
plt.grid(axis="y")

plt.tight_layout()

plt.savefig(
    "results/ari_comparison.png",
    dpi=300
)

plt.show()

print("Comparison charts generated successfully!")
