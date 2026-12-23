"""Classifier training and validation-based hyperparameter selection (SVM & RF)."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42


def train_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[Pipeline, Dict]:
    """Train an RBF-kernel SVM with StandardScaler, tuning C on the validation AUC."""
    best_model = None
    best_auc = -1.0
    best_params = {}

    for c_val in (0.1, 1.0, 5.0, 10.0):
        base_svc = SVC(
            C=c_val,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svm", CalibratedClassifierCV(base_svc, cv=3, method="sigmoid", ensemble=False)),
            ]
        )
        pipe.fit(X_train, y_train)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        val_auc = float(roc_auc_score(y_val, val_probs))
        if val_auc > best_auc:
            best_auc = val_auc
            best_model = pipe
            best_params = {"C": c_val, "val_auc": val_auc}

    return best_model, best_params


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[RandomForestClassifier, Dict]:
    """Train a Random Forest classifier, tuning max_depth on the validation AUC."""
    best_model = None
    best_auc = -1.0
    best_params = {}

    for max_depth in (10, 20, None):
        rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        val_probs = rf.predict_proba(X_val)[:, 1]
        val_auc = float(roc_auc_score(y_val, val_probs))
        if val_auc > best_auc:
            best_auc = val_auc
            best_model = rf
            best_params = {"max_depth": max_depth, "n_estimators": 300, "val_auc": val_auc}

    return best_model, best_params
