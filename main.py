"""
main.py
Entry point for the multi-model ML system.

Pipeline:
  1. Load & preprocess data
  2. Train classification models
  3. Train regression models
  4. Train clustering model
  5. Train NumPy MLP
  6. Evaluate all models and save metrics
"""

import os, sys, json, time

# make src importable when running from the project root
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import (
    load_classification_data,
    load_regression_data,
    load_clustering_data,
    summarize_dataset,
)
from src.models.classification import train_all_classifiers
from src.models.regression import train_all_regressors
from src.models.clustering import train_kmeans, find_optimal_k
from src.models.neural_network import NumpyMLP
from src.evaluation import (
    evaluate_classifier,
    evaluate_regressor,
    print_classification_results,
    print_regression_results,
    print_clustering_results,
)
from src.visualization import (
    plot_confusion_matrix,
    plot_classification_comparison,
    plot_regression_comparison,
    plot_actual_vs_predicted,
    plot_clustering,
    plot_elbow,
    plot_nn_loss,
    plot_feature_importance,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def banner(title: str):
    width = 60
    print()
    print("=" * width)
    print(f"  {title}")
    print("=" * width)


def main():
    t_start = time.time()

    # 1. Load data
    banner("STEP 1 - Load & Preprocess Data")

    clf_data = load_classification_data()
    reg_data = load_regression_data()
    clu_data = load_clustering_data()

    print("\n[Classification dataset]")
    print(summarize_dataset(clf_data))
    print("\n[Regression dataset]")
    print(summarize_dataset(reg_data))
    print("\n[Clustering dataset]")
    print(summarize_dataset(clu_data))

    # 2. Classification models
    banner("STEP 2 - Train Classification Models (KNN, DT, MLP)")

    classifiers = train_all_classifiers(clf_data["X_train"], clf_data["y_train"])

    clf_results = {}
    clf_figures = {}
    for name, model in classifiers.items():
        metrics = evaluate_classifier(
            model,
            clf_data["X_test"],
            clf_data["y_test"],
            class_names=clf_data["class_names"],
        )
        clf_results[name] = metrics
        print_classification_results(name, metrics)

        # confusion matrix per model
        import numpy as np
        cm = np.array(metrics["confusion_matrix"])
        fig_path = plot_confusion_matrix(cm, clf_data["class_names"], name)
        clf_figures[name] = fig_path

    # feature importance for the decision tree
    dt_model = classifiers["Decision Tree"]
    fi_path = plot_feature_importance(dt_model, clf_data["feature_names"], "Decision Tree")

    clf_comparison_path = plot_classification_comparison(clf_results)
    print(f"\n  Saved comparison chart -> {clf_comparison_path}")

    # 3. Regression models
    banner("STEP 3 - Train Regression Models (Linear, DT Regressor)")

    regressors = train_all_regressors(reg_data["X_train"], reg_data["y_train"])

    reg_results = {}
    for name, model in regressors.items():
        metrics = evaluate_regressor(model, reg_data["X_test"], reg_data["y_test"])
        reg_results[name] = metrics
        print_regression_results(name, metrics)

    reg_comparison_path = plot_regression_comparison(reg_results)
    avp_path = plot_actual_vs_predicted(reg_results)
    print(f"\n  Saved regression comparison -> {reg_comparison_path}")
    print(f"  Saved actual vs predicted   -> {avp_path}")

    # 4. Clustering (K-Means)
    banner("STEP 4 - K-Means Clustering")

    k_vals, inertias, silhouettes = find_optimal_k(clu_data["X_scaled"])
    elbow_path = plot_elbow(k_vals, inertias, silhouettes)

    km_model, km_labels, km_metrics = train_kmeans(clu_data["X_scaled"], n_clusters=3)
    print_clustering_results("K-Means (k=3)", km_metrics)

    cluster_path = plot_clustering(
        clu_data["X_scaled"], km_labels, clu_data["y_true"], title="K-Means on Iris Dataset"
    )
    print(f"\n  Saved clustering plot -> {cluster_path}")
    print(f"  Saved elbow curve     -> {elbow_path}")

    # 5. NumPy neural network
    banner("STEP 5 - NumPy Neural Network (Scratch MLP)")

    nn = NumpyMLP(
        input_size=clf_data["X_train"].shape[1],
        hidden1=64,
        hidden2=32,
        output_size=len(clf_data["class_names"]),
        lr=0.05,
        epochs=400,
        batch_size=16,
        random_state=42,
    )
    print("  Training NumPy MLP (400 epochs)...", end="", flush=True)
    nn.fit(clf_data["X_train"], clf_data["y_train"])
    print(" done.")

    nn_metrics = evaluate_classifier(
        nn,
        clf_data["X_test"],
        clf_data["y_test"],
        class_names=clf_data["class_names"],
    )
    print_classification_results("NumPy MLP (scratch)", nn_metrics)

    nn_loss_path = plot_nn_loss(nn.history, model_name="NumPy MLP (Scratch)")

    import numpy as np
    nn_cm = np.array(nn_metrics["confusion_matrix"])
    nn_cm_path = plot_confusion_matrix(nn_cm, clf_data["class_names"], "NumPy MLP (scratch)")

    print(f"\n  Saved loss curve -> {nn_loss_path}")

    # add the NumPy MLP to the classification comparison
    clf_results["NumPy MLP (scratch)"] = nn_metrics
    clf_figures["NumPy MLP (scratch)"] = nn_cm_path
    clf_comparison_path = plot_classification_comparison(clf_results)

    # 6. Save all metrics to JSON
    banner("STEP 6 - Save Metrics")

    all_metrics = {
        "classification": clf_results,
        "regression": reg_results,
        "clustering": km_metrics,
        "numpy_mlp": nn_metrics,
    }
    metrics_path = os.path.join(RESULTS_DIR, "all_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"  Saved metrics -> {metrics_path}")

    elapsed = time.time() - t_start
    print()
    print("=" * 60)
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"  Results: {RESULTS_DIR}/")
    print("=" * 60)
    print()


if __name__ == "__main__":
    main()
