import sklearn
from sklearn import preprocessing, metrics
from sklearn import linear_model, kernel_ridge, svm, ensemble, neighbors
from sklearn.pipeline import make_pipeline
import pandas as pd
import numpy as np
import os

import data
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn import compose, pipeline

MODEL_REGISTRY = {
    "krr" : {
        "model": kernel_ridge.KernelRidge,
        "default_overrides": {
            "kernel": "rbf"
        },
        "param_grid": {
            "alpha": np.logspace(-10, 10, 40),
            "gamma": np.logspace(-8, 10, 20),
            "kernel" : ['rbf', 'laplacian']
            },
        "scale_y": False
        },
    "ridge" : {
        "model": linear_model.Ridge,
        "default_overrides": {
            "alpha": 1.0
        },
        "param_grid": {
            "alpha": np.logspace(-10, 10, 40)
        },
        "scale_y": False
    },
    "svr": {
        "model": svm.SVR,
        "default_overrides": {
            "C": 1.0,
            "epsilon": 0.1,
            "kernel": "rbf",
            "gamma": "scale"
        },
        "param_grid": {
            "C": np.logspace(-3, 3, 7),
            "epsilon": np.linspace(0, 0.5, 6),
            "kernel": ["rbf", "linear", "poly"],
            "gamma": ["scale", "auto", 0.1, 1.0] + np.logspace(-4,0,5).tolist()
        },
        "scale_y": False
    },
    "rf": {
        "model": ensemble.RandomForestRegressor,
        "default_overrides": {
            "n_estimators": 100,
            "max_depth": None,
            "random_state": None
        },
        "param_grid": {
            "n_estimators": [50, 100, 200, 500],
            "max_depth": [None, 5, 10, 20],
            "random_state": [None, 0, 1, 2],
            "max_features": [1.0, "sqrt", 0.33],
            "min_samples_leaf": [1, 3]
        },
        "scale_y": False
    },
    "knn": {
        "model": neighbors.KNeighborsRegressor,
        "default_overrides": {
            "n_neighbors": 5,
            "weights": "uniform",
            "metric": "minkowski"
        },
        "param_grid": {
            "n_neighbors": [3, 5, 7, 9],
            "weights": ["uniform", "distance"],
            "metric": ["minkowski", "euclidean", "manhattan"],
            "p": [1, 2, 3]
        },
        "scale_y": False
    }
}

def retrieve_model_config(model_name, scale_X=True, scale_y=False, **params):
    estimator = MODEL_REGISTRY[model_name]["model"](**{**MODEL_REGISTRY[model_name]["default_overrides"], **params})
    steps = [("scaler", preprocessing.StandardScaler())] if scale_X else []
    model = pipeline.Pipeline(steps + [("model", estimator)])

    if scale_y:
        model = compose.TransfomredTargetRegressor(regressor=model,
                                                   transformer=preprocessing.StandardScaler())

    return model


def fit_predict(model_name, X_train, y_train, X_test=None, scale_X=True, scale_y=False, **params):
    model = retrieve_model_config(model_name, scale_X=scale_X, scale_y=scale_y, **params)
    model.fit(X_train, y_train)

    if X_test is None:
        print("No test set provided, using training set as test set.")
        X_test = X_train
    y_pred = model.predict(X_test)

    print(y_pred)
    return y_pred


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Models
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
def kernel_ridge_regression(X, y, X_test=None, alpha=1.0, kernel="rbf", gamma=None, scale=True, **kwargs):
    """Kernel Ridge Regression. Extra kwargs go to sklearn.kernel_ridge.KernelRidge."""
    return fit_predict("krr", X, y, X_test, scale_X=scale, **kwargs)


def ridge_regression(X, y, X_test=None, alpha=1.0, scale=True, **kwargs):
    """Ridge Regression. Extra kwargs go to sklearn.linear_model.Ridge."""
    model = linear_model.Ridge(alpha=alpha, **kwargs)
    return fit_predict("ridge", X, y, X_test, scale_X=scale, **kwargs)


def support_vector_regression(X, y, X_test=None, C=1.0, epsilon=0.1, kernel="rbf", gamma="scale", scale=True, **kwargs):
    """Support Vector Regression. Extra kwargs go to sklearn.svm.SVR."""
    model = svm.SVR(C=C, epsilon=epsilon, kernel=kernel, gamma=gamma, **kwargs)
    return fit_predict("svr", X, y, X_test, scale_X=scale, **kwargs)


def random_forest(X, y, X_test=None, n_estimators=100, max_depth=None, random_state=None, scale=False, **kwargs):
    """Random Forest regression. Extra kwargs go to sklearn.ensemble.RandomForestRegressor.

    Scaling is off by default since tree splits are invariant to feature scale.
    """
    model = ensemble.RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                           random_state=random_state, **kwargs)
    return fit_predict("random_forest", X, y, X_test, scale_X=scale, **kwargs)


def k_nearest_neighbors(X, y, X_test=None, n_neighbors=5, weights="uniform", scale=True, **kwargs):
    """k-Nearest Neighbors regression. Extra kwargs go to sklearn.neighbors.KNeighborsRegressor."""
    model = neighbors.KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights, **kwargs)
    return fit_predict("knn", X, y, X_test, scale_X=scale, **kwargs)

def eval(y_true, y_pred):
    """Evaluate regression performance using mean absolute error."""
    mae = np.mean(np.abs(y_true - y_pred))
    print("Mean Absolute Error:", mae)
    return mae

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

TARGETS = ['Density (g/cm3)', 
           'Delta Hf solid (kj/mol)', 
           'Explosive energy (kj/cc)', 
           'Shock velocity (km/s)', 
           'Particle velocity (km/s)', 
           'Speed of sound (km/s)', 
           'Pressure (Gpa)',
           'T(K)',
           'TNT Equiv (per cc)']

def __main__(model, desired_target):
    data_path = os.path.abspath("/scratch/leebrian/elton/Machine-Learning-Energetic-Molecules-Notebooks/datasets/")
    df = pd.read_csv(os.path.join(data_path, "features-Huang_Massa_data_with_all_SMILES_combined_CDS_ES_SoB.csv"))
    df.index = df['smile_id']

    X = df.drop(columns=['smile_id'] + TARGETS)
    y = df[desired_target]

    assert X.index.equals(y.index)

    maes = []
    for i in range(20):
        rng = np.random.RandomState(i)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=rng)
        
        y_pred = kernel_ridge_regression(X_train, y_train, X_test, y_test)
        maes.append(eval(y_test, y_pred))
        continue
        ridge_regression(X_train, y_train, X_test, y_test)
        support_vector_regression(X_train, y_train, X_test, y_test)
        random_forest(X_train, y_train, X_test, y_test)
        k_nearest_neighbors(X_train, y_train, X_test, y_test)

    print("AVG", np.mean(maes))

if __name__ == "__main__":
    model = "kernel_ridge"
    target = "Density (g/cm3)"
    __main__(model, target)