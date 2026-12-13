"""All scores pool held-out rows, with a fixed seven-class denominator."""

import numpy as np

from .data import K


def ratio(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)


def scores(y, pred):
    cm = np.zeros((K, K), dtype=int)
    np.add.at(cm, (y, pred), 1)
    tp = cm.diagonal()
    actual, called = cm.sum(1), cm.sum(0)
    recall = ratio(tp, actual)
    f1 = ratio(2 * tp, actual + called)
    return {
        "macro_f1": float(f1.mean()),
        "uar": float(recall.mean()),
        "accuracy": float(tp.sum() / len(y)),
        "confusion": cm.tolist(),
        "precision": ratio(tp, called).tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
    }


def calibration(y, p):
    if (
        p.shape != (len(y), K)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
        or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Expected normalized probabilities")
    p = p.astype(float)
    confidence = p.max(1)
    correct = p.argmax(1) == y
    bins = np.minimum(14, (confidence * 15).astype(int))
    n = np.bincount(bins, minlength=15)
    hits = np.bincount(bins, weights=correct, minlength=15)
    mass = np.bincount(bins, weights=confidence, minlength=15)
    return {
        "nll": float(-np.log(p[np.arange(len(y)), y].clip(1e-15)).mean()),
        "brier": float(np.square(p - np.eye(K)[y]).sum(1).mean()),
        "ece": float(np.abs(hits - mass).sum() / len(y)),
        "confidence_gap": float(confidence.mean() - correct.mean()),
        "error_confidence": float(confidence[~correct].mean()) if not correct.all() else None,
        "reliability": [
            {
                "bin": i,
                "n": int(n[i]),
                "accuracy": float(hits[i] / n[i]),
                "confidence": float(mass[i] / n[i]),
            }
            for i in range(15)
            if n[i]
        ],
    }


def changes(y, before, after):
    """For [repeat, row] inputs count only changes shared by every repeat."""
    if before.shape != after.shape or before.shape[-1] != len(y):
        raise ValueError("Misaligned comparisons")
    a = np.atleast_2d(before) == y
    b = np.atleast_2d(after) == y
    gained = int((~a & b).all(0).sum())
    lost = int((a & ~b).all(0).sum())
    return {"corrected": gained, "damaged": lost, "net": gained - lost}


def cluster_interval(y, fold, group, before, after, draws=10000, seed=42):
    """Paired, fold-stratified cluster bootstrap of seed-mean Macro-F1 differences."""
    pair = np.stack([np.atleast_2d(before), np.atleast_2d(after)])
    if pair.shape[-1] != len(y) or len(fold) != len(y) or len(group) != len(y):
        raise ValueError("Misaligned comparisons")
    groups, index = np.unique(group, return_inverse=True)
    if np.unique(np.stack([fold, group]), axis=1).shape[1] != len(groups):
        raise ValueError("A group spans folds")
    # Sufficient statistics per group, shared resampling weights for every arm and seed.
    counts = np.zeros((len(groups), 2, pair.shape[1], 3, K))
    for a, predictions in enumerate(pair):
        for s, p in enumerate(predictions):
            block = counts[:, a, s]
            np.add.at(block[:, 0], (index, y), p == y)
            np.add.at(block[:, 1], (index, y), 1)
            np.add.at(block[:, 2], (index, p), 1)

    def delta(total):
        tp, support, called = np.moveaxis(total, -2, 0)
        f = ratio(2 * tp, support + called).mean(axis=(-2, -1))
        return f[..., 1] - f[..., 0]

    rng = np.random.default_rng(seed)
    strata = [np.unique(index[fold == f]) for f in np.unique(fold)]
    estimates = []
    for start in range(0, draws, 100):
        size = min(100, draws - start)
        totals = np.zeros((size, *counts.shape[1:]))
        for ids in strata:
            weights = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=size)
            totals += np.tensordot(weights, counts[ids], axes=1)
        estimates.extend(delta(totals))
    return {
        "delta": float(delta(counts.sum(0))),
        "draws": draws,
        "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
    }
