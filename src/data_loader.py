"""
data_loader.py
Loading and preprocessing of datasets for classification,
regression, and clustering tasks.
"""

import numpy as np
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_classification_data(test_size: float = 0.2, random_state: int = 42):
    """
    Load the Iris dataset for classification tasks.

    Returns:
        dict with X_train, X_test, y_train, y_test, feature_names, class_names, X_scaled, y
    """
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = list(iris.feature_names)
    class_names = list(iris.target_names)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "class_names": class_names,
        "X_scaled": X_scaled,
        "y": y,
        "scaler": scaler,
        "dataset_name": "Iris",
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "n_classes": len(class_names),
    }


def load_regression_data(test_size: float = 0.2, random_state: int = 42):
    """
    Load the Diabetes dataset for regression tasks.

    Returns:
        dict with X_train, X_test, y_train, y_test, feature_names
    """
    diabetes = load_diabetes()
    X, y = diabetes.data, diabetes.target
    feature_names = list(diabetes.feature_names)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "X_scaled": X_scaled,
        "y": y,
        "scaler": scaler,
        "dataset_name": "Diabetes",
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
    }


def load_clustering_data():
    """
    Load the Iris dataset (without labels) for clustering tasks.

    Returns:
        dict with X_scaled, y_true (for evaluation), feature_names
    """
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = list(iris.feature_names)
    class_names = list(iris.target_names)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return {
        "X_scaled": X_scaled,
        "y_true": y,
        "feature_names": feature_names,
        "class_names": class_names,
        "dataset_name": "Iris (Clustering)",
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
    }


def summarize_dataset(data: dict) -> str:
    """Return a human-readable summary string of a dataset dict."""
    lines = [
        f"  Dataset      : {data.get('dataset_name', 'Unknown')}",
        f"  Samples      : {data.get('n_samples', '?')}",
        f"  Features     : {data.get('n_features', '?')}",
    ]
    if "n_classes" in data:
        lines.append(f"  Classes      : {data['n_classes']} ({', '.join(data['class_names'])})")
    if "X_train" in data:
        lines.append(f"  Train / Test : {len(data['X_train'])} / {len(data['X_test'])}")
    return "\n".join(lines)
