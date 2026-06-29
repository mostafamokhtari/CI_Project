"""
visualization.py
All matplotlib/seaborn plotting functions.
Figures are saved to the results/ directory.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# colour palette
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight"})


def _save(fig, filename: str) -> str:
    path = os.path.join(RESULTS_DIR, filename)
    fig.savefig(path)
    plt.close(fig)
    return path


#  Confusion Matrix

def plot_confusion_matrix(cm, class_names, model_name: str) -> str:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=12, fontweight="bold")
    fname = f"cm_{model_name.lower().replace(' ', '_')}.png"
    return _save(fig, fname)


#  Classification comparison bar chart

def plot_classification_comparison(results: dict) -> str:
    """
    results: {model_name: metrics_dict}
    """
    models = list(results.keys())
    metrics_keys = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 Score (macro)"]
    labels = ["Accuracy", "Precision", "Recall", "F1 Score"]

    x = np.arange(len(models))
    width = 0.18
    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (mkey, mlabel) in enumerate(zip(metrics_keys, labels)):
        vals = [results[m][mkey] for m in models]
        bars = ax.bar(x + i * width, vals, width, label=mlabel, color=PALETTE[i])
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Classification Models - Performance Comparison", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    return _save(fig, "classification_comparison.png")


#  Regression comparison bar chart

def plot_regression_comparison(results: dict) -> str:
    models = list(results.keys())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Left: MAE / RMSE
    for i, metric in enumerate(["MAE", "RMSE"]):
        vals = [results[m][metric] for m in models]
        axes[0].bar(
            [m + f"\n{metric}" for m in models],
            vals,
            color=[PALETTE[0], PALETTE[1]] * len(models),
            alpha=0.85,
        )
    axes[0].set_title("MAE & RMSE (lower = better)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Error")

    # Right: R²
    r2_vals = [results[m]["R²"] for m in models]
    bars = axes[1].bar(models, r2_vals, color=PALETTE[2:], alpha=0.85)
    for bar, v in zip(bars, r2_vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title("R² Score (higher = better)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("R²")

    fig.suptitle("Regression Models - Performance Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    return _save(fig, "regression_comparison.png")


#  Scatter plot: actual vs predicted (regression)

def plot_actual_vs_predicted(results: dict) -> str:
    models = list(results.keys())
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, (name, m) in zip(axes, results.items()):
        y_test = np.array(m["y_test"])
        y_pred = np.array(m["y_pred"])
        ax.scatter(y_test, y_pred, alpha=0.55, color=PALETTE[0], edgecolors="white", s=30)
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", linewidth=1.2, label="Perfect fit")
        ax.set_xlabel("Actual", fontsize=10)
        ax.set_ylabel("Predicted", fontsize=10)
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)

    fig.suptitle("Actual vs Predicted Values - Regression", fontsize=13, fontweight="bold")
    plt.tight_layout()
    return _save(fig, "actual_vs_predicted.png")


#  Clustering scatter (first 2 PCA components)

def plot_clustering(X, labels, true_labels, title: str = "K-Means Clustering") -> str:
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Predicted clusters
    for cluster_id in np.unique(labels):
        mask = labels == cluster_id
        axes[0].scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            label=f"Cluster {cluster_id}",
            alpha=0.75, s=40,
        )
    axes[0].set_title("K-Means Clusters (PCA 2D)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    axes[0].legend(fontsize=8)

    # True labels
    for cls in np.unique(true_labels):
        mask = true_labels == cls
        axes[1].scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            label=f"True class {cls}",
            alpha=0.75, s=40,
        )
    axes[1].set_title("True Class Labels (PCA 2D)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    axes[1].legend(fontsize=8)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    return _save(fig, "clustering.png")


#  Elbow curve

def plot_elbow(k_vals, inertias, silhouettes) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(k_vals, inertias, "o-", color=PALETTE[0], linewidth=2)
    axes[0].set_xlabel("k (Number of Clusters)")
    axes[0].set_ylabel("Inertia")
    axes[0].set_title("Elbow Method", fontsize=11, fontweight="bold")

    axes[1].plot(k_vals, silhouettes, "s-", color=PALETTE[1], linewidth=2)
    axes[1].set_xlabel("k (Number of Clusters)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_title("Silhouette Score vs k", fontsize=11, fontweight="bold")

    fig.suptitle("Optimal Number of Clusters", fontsize=13, fontweight="bold")
    plt.tight_layout()
    return _save(fig, "elbow_curve.png")


#  Neural network loss curve

def plot_nn_loss(history: list, model_name: str = "NumPy MLP") -> str:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history, color=PALETTE[3], linewidth=1.8)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax.set_title(f"{model_name} - Training Loss Curve", fontsize=12, fontweight="bold")
    ax.fill_between(range(len(history)), history, alpha=0.15, color=PALETTE[3])
    return _save(fig, "nn_loss_curve.png")


#  Feature importance (Decision Tree)

def plot_feature_importance(model, feature_names: list, model_name: str) -> str:
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_names = [feature_names[i] for i in indices]
    sorted_imp = importances[indices]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(sorted_names[::-1], sorted_imp[::-1], color=PALETTE[0], alpha=0.85)
    ax.set_xlabel("Feature Importance", fontsize=11)
    ax.set_title(f"Feature Importance - {model_name}", fontsize=12, fontweight="bold")
    for bar, val in zip(bars, sorted_imp[::-1]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)
    return _save(fig, f"feature_importance_{model_name.lower().replace(' ', '_')}.png")
