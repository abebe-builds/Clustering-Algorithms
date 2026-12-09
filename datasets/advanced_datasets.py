
"""
Advanced Dataset Generation and Visualization
Project: Clustering Algorithms in Machine Learning

This program generates and visualizes two datasets:
1. Two Moons Dataset
2. Concentric Circles Dataset

Each original group is displayed using a different color.
"""

import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_circles


# ==========================================
# 1. GENERATE DATASETS
# ==========================================

# Two Moons Dataset
X_moons, y_moons = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# Concentric Circles Dataset
X_circles, y_circles = make_circles(
    n_samples=300,
    factor=0.5,
    noise=0.05,
    random_state=42
)


# ==========================================
# 2. DEFINE VISUALIZATION COLORS
# ==========================================

COLORS = {
    "first": "#2563EB",   # Blue
    "second": "#F59E0B"   # Orange
}


# ==========================================
# 3. VISUALIZE TWO MOONS DATASET
# ==========================================

plt.figure(figsize=(9, 6))

# First crescent
plt.scatter(
    X_moons[y_moons == 0, 0],
    X_moons[y_moons == 0, 1],
    color=COLORS["first"],
    label="Group 1 - Upper Crescent",
    s=45,
    alpha=0.9,
    edgecolors="white",
    linewidths=0.4
)

# Second crescent
plt.scatter(
    X_moons[y_moons == 1, 0],
    X_moons[y_moons == 1, 1],
    color=COLORS["second"],
    label="Group 2 - Lower Crescent",
    s=45,
    alpha=0.9,
    edgecolors="white",
    linewidths=0.4
)

plt.title(
    "Two Moons Dataset",
    fontsize=16,
    fontweight="bold",
    pad=15
)

plt.xlabel("Feature 1", fontsize=12)
plt.ylabel("Feature 2", fontsize=12)

plt.legend(
    title="Original Groups",
    fontsize=10,
    frameon=True
)

plt.grid(
    True,
    linestyle="--",
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    "results/two_moons_dataset.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 4. VISUALIZE CONCENTRIC CIRCLES DATASET
# ==========================================

plt.figure(figsize=(9, 6))

# Outer circle
plt.scatter(
    X_circles[y_circles == 0, 0],
    X_circles[y_circles == 0, 1],
    color=COLORS["first"],
    label="Group 1 - Outer Circle",
    s=45,
    alpha=0.9,
    edgecolors="white",
    linewidths=0.4
)

# Inner circle
plt.scatter(
    X_circles[y_circles == 1, 0],
    X_circles[y_circles == 1, 1],
    color=COLORS["second"],
    label="Group 2 - Inner Circle",
    s=45,
    alpha=0.9,
    edgecolors="white",
    linewidths=0.4
)

plt.title(
    "Concentric Circles Dataset",
    fontsize=16,
    fontweight="bold",
    pad=15
)

plt.xlabel("Feature 1", fontsize=12)
plt.ylabel("Feature 2", fontsize=12)

plt.legend(
    title="Original Groups",
    fontsize=10,
    frameon=True
)

plt.grid(
    True,
    linestyle="--",
    alpha=0.25
)

plt.axis("equal")
plt.tight_layout()

plt.savefig(
    "results/circles_dataset.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 5. DISPLAY DATASET INFORMATION
# ==========================================

print("=" * 50)
print("ADVANCED DATASETS GENERATED SUCCESSFULLY")
print("=" * 50)

print("\nTwo Moons Dataset")
print("Number of data points:", len(X_moons))
print("Number of features:", X_moons.shape[1])
print("Number of original groups:", len(set(y_moons)))

print("\nConcentric Circles Dataset")
print("Number of data points:", len(X_circles))
print("Number of features:", X_circles.shape[1])
print("Number of original groups:", len(set(y_circles)))

print("\nGenerated files:")
print("1. results/two_moons_dataset.png")
print("2. results/circles_dataset.png")

print("\nAll datasets and visualizations are ready!")
