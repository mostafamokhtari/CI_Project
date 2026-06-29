"""
classification.py
Supervised classification models:
  - K-Nearest Neighbors (KNN)
  - Decision Tree Classifier
  - MLP Classifier (sklearn)
"""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier


def build_knn(n_neighbors: int = 5, **kwargs):
    """Return a fitted-ready KNN classifier."""
    return KNeighborsClassifier(n_neighbors=n_neighbors, **kwargs)


def build_decision_tree(max_depth: int = 5, random_state: int = 42, **kwargs):
    """Return a fitted-ready Decision Tree classifier."""
    return DecisionTreeClassifier(max_depth=max_depth, random_state=random_state, **kwargs)


def build_mlp(
    hidden_layer_sizes=(100, 50),
    activation="relu",
    max_iter=500,
    random_state=42,
    **kwargs,
):
    """Return a fitted-ready MLP (Multi-Layer Perceptron) classifier."""
    return MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        max_iter=max_iter,
        random_state=random_state,
        **kwargs,
    )


def train_all_classifiers(X_train, y_train):
    """
    Train KNN, Decision Tree, and MLP on the provided training data.

    Returns:
        dict mapping model name -> fitted model
    """
    models = {
        "KNN (k=5)": build_knn(n_neighbors=5),
        "Decision Tree": build_decision_tree(max_depth=5),
        "MLP Neural Network": build_mlp(hidden_layer_sizes=(100, 50)),
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"  Trained: {name}")
    return models
