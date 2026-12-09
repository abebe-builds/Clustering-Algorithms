# Clustering Algorithms in Machine Learning

## 1. Introduction

Clustering is an unsupervised machine learning technique used to group similar data points based on their characteristics.

This project explores and compares seven clustering algorithms. The main purpose is to understand how different clustering approaches work and how they perform on different datasets.

## 2. Project Objectives

- Understand the basic concepts of clustering.
- Implement and study seven clustering algorithms.
- Visualize the results of each algorithm.
- Evaluate the clustering results using performance metrics.
- Compare the strengths and limitations of different algorithms.

## 3. Algorithms Covered

| No. | Algorithm               | Category       |
| --- | ----------------------- | -------------- |
| 1   | K-Means                 | Centroid-based |
| 2   | K-Medoids               | Centroid-based |
| 3   | Hierarchical Clustering | Hierarchical   |
| 4   | DBSCAN                  | Density-based  |
| 5   | HDBSCAN                 | Density-based  |
| 6   | Gaussian Mixture Model  | Model-based    |
| 7   | Spectral Clustering     | Graph-based    |

## 4. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy

## 5. Project Structure

```text
Clustering-Algorithms/
├── algorithms/
├── datasets/
├── results/
├── comparison.py
├── visualize_comparison.py
├── main.py
├── requirements.txt
└── README.md
```

## 6. Datasets

The project uses generated datasets for experiments.

- Blobs dataset
- Two Moons dataset
- Circles dataset

These datasets help demonstrate how clustering algorithms behave with different data structures.

## 7. Evaluation Metrics

The algorithms are evaluated using:

- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index
- Adjusted Rand Index

## 8. How to Run the Project

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the project folder

```bash
cd Clustering-Algorithms
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the environment on Windows PowerShell

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Run an algorithm

```bash
python algorithms/kmeans.py
```

Other algorithms can be run using their respective filenames.

### Step 7: Run the comparison

```bash
python comparison.py
```

### Step 8: Generate comparison charts

```bash
python visualize_comparison.py
```

## 9. Results

The results folder contains the generated clustering visualizations and comparison results.

Actual experimental findings are discussed in the final project report.

## 10. Conclusion

This project provides a practical study of seven clustering algorithms.

By applying them to different datasets and comparing their results, the project demonstrates that different clustering algorithms have different characteristics, advantages, and limitations.
