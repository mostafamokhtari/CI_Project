# Multi-Model Machine Learning System for Data Analysis and Prediction

## Overview

This project builds a complete machine learning pipeline that loads datasets, preprocesses them, trains multiple models across different ML paradigms, evaluates their performance, and produces a comprehensive comparison report.

## Features

- **Data Loading & Preprocessing**: Handles tabular datasets with normalization and train/test splitting
- **Supervised Learning – Classification**: K-Nearest Neighbors (KNN), Decision Tree, Multi-Layer Perceptron (MLP Neural Network)
- **Supervised Learning – Regression**: Linear Regression, Decision Tree Regressor
- **Unsupervised Learning – Clustering**: K-Means Clustering
- **Evaluation**: Accuracy, Precision, Recall, F1 (classification); MAE, MSE, RMSE, R² (regression); Silhouette Score (clustering)
- **Visualization**: Confusion matrices, learning curves, cluster plots, comparison bar charts
- **Metrics export**: All results saved to a JSON file for later analysis

## Project Structure

```
CI_Project/
├── README.md
├── requirements.txt
├── main.py                   ← Entry point
├── src/
│   ├── data_loader.py        ← Dataset loading & preprocessing
│   ├── evaluation.py         ← Metrics computation
│   ├── visualization.py      ← Plot generation
│   └── models/
│       ├── classification.py ← KNN, Decision Tree, MLP
│       ├── regression.py     ← Linear Regression, DT Regressor
│       ├── clustering.py     ← K-Means
│       └── neural_network.py ← Pure NumPy neural network
└── results/                  ← Saved figures & metrics JSON
```

## Datasets

| Task | Dataset | Target |
|------|---------|--------|
| Classification | Iris (sklearn) | Flower species (3 classes) |
| Regression | Diabetes (sklearn) | Disease progression (continuous) |
| Clustering | Iris features | Natural groupings |

## How to Run

```bash
# 1. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python main.py
```

Figures and the metrics JSON will be saved in `results/`.

## Models Summary

| Model | Task | Key Hyperparameters |
|-------|------|---------------------|
| KNN | Classification | k=5, euclidean distance |
| Decision Tree | Classification | max_depth=5 |
| MLP (sklearn) | Classification | hidden=(100,50), relu |
| Linear Regression | Regression | - |
| DT Regressor | Regression | max_depth=5 |
| K-Means | Clustering | k=3 |
| NumPy MLP | Classification | 2 hidden layers, sigmoid |
