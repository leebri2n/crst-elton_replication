"""
Regression models for the Elton et al. (2018) replication.

There are two ways to run a model:

* Fixed hyperparameters: there is one function per model. Each one fits on
  (X_train, y_train) and returns the prediction vector for X_test, or for
  X_train when X_test is not given:

      y_pred = kernel_ridge_regression(X_train, y_train, X_test, alpha=0.1, gamma=0.01)

* Tuned hyperparameters: gridsearch_model() runs a cross-validated grid search
  on the training split only. It refits the best setting on the whole training
  split and then predicts the test split:

      result = gridsearch_model("krr", X_train, y_train, X_test, y_test)
      result["y_pred"], result["best_params"], result["test_scores"]

Every model is wrapped in a Pipeline. Its StandardScaler is refit inside each
CV fold, so held-out rows never affect the scaling.
"""
import os

import numpy as np
import pandas as pd
from sklearn import (compose, ensemble, kernel_ridge, linear_model, metrics,
                     model_selection, neighbors, pipeline, preprocessing, svm)

import featurizations


# Each entry has:
#   estimator: the sklearn regressor class
#   defaults:  fixed parameters used unless overridden
#   grid:      default search space for gridsearch_model (plain parameter names)
#   scale_y:   whether to standardize the target by default
MODELS = {
    "krr": {
        "estimator": kernel_ridge.KernelRidge,
        # sklearn's own default kernel is "linear", which is plain ridge regression.
        "defaults": {"kernel": "rbf"},
        "grid": {
            "kernel": ["rbf", "laplacian"],
            "alpha": np.logspace(-4, 0, 5).tolist(),
            "gamma": np.logspace(-4, 0, 5).tolist(),
        },
        "scale_y": False,
    },
    "ridge": {
        "estimator": linear_model.Ridge,
        "defaults": {},
        "grid": {"alpha": np.logspace(-4, 3, 15).tolist()},
        "scale_y": False,
    },
    "svr": {
        "estimator": svm.SVR,
        "defaults": {"kernel": "rbf"},
        "grid": {
            "C": np.logspace(-1, 3, 5).tolist(),
            "gamma": np.logspace(-4, 0, 5).tolist(),
            "epsilon": [0.01, 0.05, 0.1, 0.2],
        },
        # epsilon is measured in units of y. Standardizing y lets one grid work
        # for every target (density ~1.8 g/cc as well as heats of formation in kJ/mol).
        "scale_y": True,
    },
    "rf": {
        "estimator": ensemble.RandomForestRegressor,
        "defaults": {"random_state": 0},
        "grid": {
            "n_estimators": [200, 500],
            "max_depth": [None, 10],
            "max_features": [1.0, "sqrt", 0.33],
            "min_samples_leaf": [1, 3],
        },
        "scale_y": False,
    },
    "knn": {
        "estimator": neighbors.KNeighborsRegressor,
        "defaults": {},
        "grid": {
            "n_neighbors": list(range(1, 16)),
            "weights": ["uniform", "distance"],
            "p": [1, 2],
        },
        "scale_y": False,
    },
}


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Building and fitting
def build_model(name, scale_X=True, scale_y=None, **params):
    """Return an unfitted model `name` (a key of MODELS) wrapped in a Pipeline.

    scale_X: standardize features before the estimator.
    scale_y: standardize the target (predictions come back in original units).
        None uses the model's default from MODELS.
    params: estimator parameters by their plain names (alpha=0.1, not
        model__alpha=0.1). They override MODELS[name]["defaults"].
    """
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; choose from {list(MODELS)}")
    spec = MODELS[name]

    estimator = spec["estimator"](**{**spec["defaults"], **params})
    steps = [("scaler", preprocessing.StandardScaler())] if scale_X else []
    model = pipeline.Pipeline(steps + [("model", estimator)])

    if scale_y is None:
        scale_y = spec["scale_y"]
    if scale_y:
        model = compose.TransformedTargetRegressor(
            regressor=model, transformer=preprocessing.StandardScaler())
    return model


def _param_prefix(model):
    """Prefix that reaches the estimator's parameters inside build_model's wrapping."""
    if isinstance(model, compose.TransformedTargetRegressor):
        return "regressor__model__"
    return "model__"


def fit_predict(name, X_train, y_train, X_test=None, scale_X=True, scale_y=None, **params):
    """Fit model `name` on the training data and return its prediction vector.

    Predicts X_test, or X_train itself when X_test is None.
    """
    model = build_model(name, scale_X=scale_X, scale_y=scale_y, **params)
    model.fit(X_train, y_train)
    return model.predict(X_train if X_test is None else X_test)


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# One function per model. Each returns predictions for X_test (or X_train if
# X_test is None). Extra keyword arguments go to the sklearn estimator.
def kernel_ridge_regression(X_train, y_train, X_test=None, scale_X=True, scale_y=None, **params):
    """Kernel ridge regression (sklearn KernelRidge, RBF kernel by default).

    params: e.g. alpha, kernel ("rbf", "laplacian", ...), gamma.
    """
    return fit_predict("krr", X_train, y_train, X_test, scale_X=scale_X, scale_y=scale_y, **params)


def ridge_regression(X_train, y_train, X_test=None, scale_X=True, scale_y=None, **params):
    """Linear ridge regression (sklearn Ridge).

    params: e.g. alpha.
    """
    return fit_predict("ridge", X_train, y_train, X_test, scale_X=scale_X, scale_y=scale_y, **params)


def support_vector_regression(X_train, y_train, X_test=None, scale_X=True, scale_y=None, **params):
    """Support vector regression (sklearn SVR, RBF kernel). The target is standardized by default.

    params: e.g. C, gamma, epsilon (epsilon is in standardized-y units when scale_y is on).
    """
    return fit_predict("svr", X_train, y_train, X_test, scale_X=scale_X, scale_y=scale_y, **params)


def random_forest(X_train, y_train, X_test=None, scale_X=True, scale_y=None, **params):
    """Random forest regression (sklearn RandomForestRegressor, random_state=0 by default).

    params: e.g. n_estimators, max_depth, max_features, min_samples_leaf.
    """
    return fit_predict("rf", X_train, y_train, X_test, scale_X=scale_X, scale_y=scale_y, **params)


def k_nearest_neighbors(X_train, y_train, X_test=None, scale_X=True, scale_y=None, **params):
    """k-nearest neighbors regression (sklearn KNeighborsRegressor).

    params: e.g. n_neighbors, weights ("uniform" or "distance"), p (1 = Manhattan, 2 = Euclidean).
    """
    return fit_predict("knn", X_train, y_train, X_test, scale_X=scale_X, scale_y=scale_y, **params)


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Hyperparameter search and scoring
def gridsearch_model(name, X_train, y_train, X_test, y_test=None, param_grid=None, cv=5,
                     scoring="neg_mean_absolute_error", scale_X=True, scale_y=None,
                     n_jobs=-1, random_state=0, verbose=0, **params):
    """Tune model `name` by grid search on the training split, then predict the test split.

    Cross-validation uses only (X_train, y_train). The best setting is refit on
    the whole training split and used to predict X_test, so the test split
    plays no part in choosing hyperparameters.

    param_grid: dict, or list of dicts, mapping plain estimator parameter names
        to candidate values. Defaults to MODELS[name]["grid"]. Keys that already
        contain "__" are passed to GridSearchCV unchanged.
    cv: number of folds (a shuffled KFold seeded with random_state; the rows
        are sorted by molecule number, so unshuffled folds would be biased) or
        any sklearn CV splitter.
    scoring: any sklearn scorer name. Default is MAE, as reported by Elton et al.
    params: fixed estimator parameters that are not searched.

    Returns a dict:
        model        the best pipeline, refit on the whole training split
        best_params  the best hyperparameters, by plain names
        cv_score     mean CV score of best_params (sklearn's sign convention:
                     higher is better, so MAE comes back negative)
        cv_results   DataFrame with one row per grid point
        y_pred       predictions for X_test
        test_scores  evaluate(y_test, y_pred), or None when y_test is not given
    """
    model = build_model(name, scale_X=scale_X, scale_y=scale_y, **params)
    prefix = _param_prefix(model)

    grid = MODELS[name]["grid"] if param_grid is None else param_grid
    grids = grid if isinstance(grid, list) else [grid]
    grids = [{(k if "__" in k else prefix + k): v for k, v in g.items()} for g in grids]

    if isinstance(cv, int):
        cv = model_selection.KFold(n_splits=cv, shuffle=True, random_state=random_state)

    search = model_selection.GridSearchCV(model, grids, scoring=scoring, cv=cv,
                                          n_jobs=n_jobs, verbose=verbose)
    search.fit(X_train, y_train)
    y_pred = search.predict(X_test)

    return {
        "name": name,
        "model": search.best_estimator_,
        "best_params": {k.removeprefix(prefix): v for k, v in search.best_params_.items()},
        "cv_score": float(search.best_score_),
        "cv_results": pd.DataFrame(search.cv_results_),
        "y_pred": y_pred,
        "test_scores": None if y_test is None else evaluate(y_test, y_pred),
    }


def evaluate(y_true, y_pred):
    """MAE, RMSE and R^2 of a prediction vector."""
    return {
        "MAE": float(metrics.mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(metrics.mean_squared_error(y_true, y_pred))),
        "R2": float(metrics.r2_score(y_true, y_pred)),
    }


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
DATA_PATH = "/scratch/leebrian/elton/Machine-Learning-Energetic-Molecules-Notebooks/datasets/"
RAW_FILE = "Huang_Massa_data_with_all_SMILES.xlsx"
FEATURES_FILE = "repfeat-Huang_Massa_data_with_all_SMILES_CDS_ES_SoB.csv"
TARGET = None  # TODO: set to the property column in RAW_FILE to predict


def __main__():
    data_path = os.path.abspath(DATA_PATH)
    X = pd.read_csv(os.path.join(data_path, FEATURES_FILE), index_col=0)

    # Load the raw table the same way construct_dataset() did, so its rows line up with X.
    raw = featurizations.load_data_with_mols(data_path, RAW_FILE)
    if not X.index.equals(raw.index):
        raise ValueError(f"{FEATURES_FILE} rows do not match {RAW_FILE}; rebuild the features.")
    if TARGET is None:
        print("Set TARGET in models.py to one of these columns:", list(raw.columns))
        return

    y = raw[TARGET]
    keep = y.notna()
    X, y = X[keep], y[keep]

    X_train, X_test, y_train, y_test = model_selection.train_test_split(
        X, y, test_size=0.2, random_state=0)

    for name in MODELS:
        result = gridsearch_model(name, X_train, y_train, X_test, y_test)
        print(f"{name:6s} test {result['test_scores']}  best {result['best_params']}")


if __name__ == "__main__":
    __main__()
