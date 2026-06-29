"""
regression.py
Supervised regression models:
  - Linear Regression
  - Decision Tree Regressor
"""

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor


def build_linear_regression(**kwargs):
    """Return a fitted-ready Linear Regression model."""
    return LinearRegression(**kwargs)


def build_dt_regressor(max_depth: int = 5, random_state: int = 42, **kwargs):
    """Return a fitted-ready Decision Tree Regressor."""
    return DecisionTreeRegressor(max_depth=max_depth, random_state=random_state, **kwargs)


def train_all_regressors(X_train, y_train):
    """
    Train Linear Regression and Decision Tree Regressor on training data.

    Returns:
        dict mapping model name -> fitted model
    """
    models = {
        "Linear Regression": build_linear_regression(),
        "Decision Tree Regressor": build_dt_regressor(max_depth=5),
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"  Trained: {name}")
    return models
