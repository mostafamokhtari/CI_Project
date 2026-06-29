"""
evaluation.py
Compute and collect metrics for all model types.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# classification metrics
def evaluate_classifier(model, X_test, y_test, class_names=None):
    """
    Evaluate a classifier and return a metrics dict.

    Works with sklearn models (having .predict) and our NumpyMLP.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision (macro)": round(
            precision_score(y_test, y_pred, average="macro", zero_division=0), 4
        ),
        "Recall (macro)": round(
            recall_score(y_test, y_pred, average="macro", zero_division=0), 4
        ),
        "F1 Score (macro)": round(
            f1_score(y_test, y_pred, average="macro", zero_division=0), 4
        ),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "y_pred": y_pred.tolist(),
        "y_test": y_test.tolist(),
        "class_names": class_names or [],
    }
    return metrics


# regression metrics
def evaluate_regressor(model, X_test, y_test):
    """Return regression metrics dict."""
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    metrics = {
        "MAE": round(float(mae), 4),
        "MSE": round(float(mse), 4),
        "RMSE": round(float(rmse), 4),
        "R²": round(float(r2), 4),
        "y_pred": y_pred.tolist(),
        "y_test": y_test.tolist(),
    }
    return metrics


# summary helpers
def print_classification_results(name: str, metrics: dict):
    print(f"\n  {'-'*40}")
    print(f"  Model       : {name}")
    print(f"  Accuracy    : {metrics['Accuracy']:.4f}")
    print(f"  Precision   : {metrics['Precision (macro)']:.4f}")
    print(f"  Recall      : {metrics['Recall (macro)']:.4f}")
    print(f"  F1 Score    : {metrics['F1 Score (macro)']:.4f}")


def print_regression_results(name: str, metrics: dict):
    print(f"\n  {'-'*40}")
    print(f"  Model       : {name}")
    print(f"  MAE         : {metrics['MAE']:.4f}")
    print(f"  MSE         : {metrics['MSE']:.4f}")
    print(f"  RMSE        : {metrics['RMSE']:.4f}")
    print(f"  R²          : {metrics['R²']:.4f}")


def print_clustering_results(name: str, metrics: dict):
    print(f"\n  {'-'*40}")
    print(f"  Model       : {name}")
    print(f"  Inertia     : {metrics['Inertia']:.4f}")
    print(f"  Silhouette  : {metrics['Silhouette Score']:.4f}")
    print(f"  Clusters    : {metrics['n_clusters']}")
