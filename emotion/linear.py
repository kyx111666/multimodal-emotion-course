"""Select regularization inside each training partition."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import LinearSVC

from .data import K, class_weights
from .metrics import scores

# Strongest regularization first, for deterministic final tie resolution.
GRID = {
    "lr": (0.01, 0.1, 1.0, 10.0, 100.0),
    "svm": (0.001, 0.01, 0.1, 1.0, 10.0),
    "ridge": (0.1, 0.01, 0.001, 0.0001, 0.00001),
}


def assignments(y, source, train, seed):
    result = np.full(len(y), -1)
    rng = np.random.default_rng(seed)
    strata = {}
    for row in train:
        strata.setdefault((source[row], y[row]), []).append(row)
    for key in sorted(strata):
        members = rng.permutation(strata[key])
        result[members] = np.arange(len(members)) % 3
    return result


def transform(pooled, fit, rows):
    parts = []
    for x, present in pooled:
        valid = fit[present[fit]]
        if not len(valid):
            raise ValueError("No valid fit rows for this stream")
        block = x[rows] - x[valid].mean(0)
        block[~present[rows]] = 0
        parts.append(block / np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-12))
    return np.hstack(parts) / np.sqrt(len(parts))


def predict(method, strength, x, y, query):
    weights = class_weights(y)[y]
    target = y
    if method == "ridge":
        model = Ridge(alpha=strength, solver="cholesky")
        weights /= weights.sum()
        target = np.eye(K)[y]
    elif method == "lr":
        model = LogisticRegression(C=strength, solver="lbfgs", max_iter=2000, tol=1e-4)
    elif method == "svm":
        model = LinearSVC(C=strength, dual=False, max_iter=5000, random_state=42, tol=1e-4)
    else:
        raise ValueError("Unknown classifier")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, target, sample_weight=weights)
    if method == "lr":
        return model.predict_proba(query)
    return model.predict(query) if method == "ridge" else model.decision_function(query)


def choose(records):
    return max(records, key=lambda item: (item["macro_f1"], item["uar"]))["value"]


def nested(data, pooled, method, train, hold, seed, log):
    fold = assignments(data.y, data.source, train, seed)
    predicted = {v: np.full(len(data.y), -1) for v in GRID[method]}
    for j in range(3):
        fit = train[fold[train] != j]
        val = train[fold[train] == j]
        if not len(val):
            raise ValueError("Empty inner fold")
        x, query = (transform(pooled, fit, ids) for ids in (fit, val))
        for v in GRID[method]:
            predicted[v][val] = predict(method, v, x, data.y[fit], query).argmax(1)
    records = []
    for v, labels in predicted.items():
        m = scores(data.y[train], labels[train])
        records.append({"value": v, "macro_f1": m["macro_f1"], "uar": m["uar"]})
    selected = choose(records)
    log.append({"candidates": records, "chosen": selected})
    x, query = (transform(pooled, train, ids) for ids in (train, hold))
    return predict(method, selected, x, data.y[train], query)
