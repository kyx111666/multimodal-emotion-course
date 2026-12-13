"""Explicit outer-fold experiments. Keep row-level arrays in memory only."""

import numpy as np

from .data import ARMS, K, describe
from .linear import GRID, nested
from .metrics import calibration, changes, cluster_interval, scores
from .neural import FULL, fit_arm

SEEDS = (17, 42, 2026)


def late(af, g):
    return (2 * af + g) / 3


def summarize(y, outputs):
    summary = {}
    for name, value in outputs.items():
        if not np.isfinite(value).all():
            raise ValueError("Incomplete out-of-fold coverage")
        summary[name] = scores(y, value.argmax(1))
        if not name.startswith(("svm_", "ridge_")):
            summary[name].update(calibration(y, value))
    return summary


def insert(storage, batch, hold, n):
    for key, value in batch.items():
        if key not in storage:
            storage[key] = np.full((n, K), np.nan)
        if np.isfinite(storage[key][hold]).any():
            raise ValueError("Repeated out-of-fold row")
        storage[key][hold] = value


def stratified(data, seed, preview=False, cfg=FULL):
    if data.grouped:
        raise ValueError("Wrong protocol")
    n = len(data.y)
    outputs, trace = {}, []
    pooled = {k: tuple(t.numpy() for t in stream.pool()) for k, stream in data.streams.items()}
    arms = ARMS if preview else ("AF", "GAF")
    for f, (train, hold) in enumerate(data.splits()):
        selection, history = {}, {}
        trace.append({"fold": f, "selection": selection, "online_ce": history})
        for arm in arms:
            for method in GRID:
                key = method + "_" + arm
                selection[key] = []
                value = nested(
                    data, [pooled[k] for k in arm], method, train, hold, seed, selection[key]
                )
                insert(outputs, {key: value}, hold, n)

        def run(arm, train=train, hold=hold, history=history, **kwargs):
            batch = fit_arm(data, arm, train, hold, seed, cfg, history, **kwargs)
            insert(outputs, batch, hold, n)

        for arm in ARMS if preview else ("AF", "GAF", "G"):
            heads = ("copy", "linear", "cosine") if preview and arm in ("AF", "GAF") else ()
            run(arm, extras=heads)
        run("AF", matched=True)
        if preview:
            run("GAF", balanced=True)

    outputs["late"] = late(outputs["AF"], outputs["G"])
    if preview:
        outputs["average"] = (outputs["F"] + outputs["A"] + outputs["G"]) / 3
    labels = {k: v.argmax(1) for k, v in outputs.items()}
    pairs = {
        p + "AF_to_GAF": changes(data.y, labels[p + "AF"], labels[p + "GAF"])
        for p in ("", "lr_", "svm_", "ridge_")
    }
    pairs["GAF_to_late"] = changes(data.y, labels["GAF"], labels["late"])
    return {
        "seed": seed,
        "preview": preview,
        "scores": summarize(data.y, outputs),
        "comparisons": pairs,
        "folds": trace,
    }, (labels["AF"], labels["GAF"])


def run_main(first, second=None, seeds=SEEDS, cfg=FULL):
    if second is not None and (
        second.streams is not first.streams
        or any(
            not np.array_equal(getattr(first, key), getattr(second, key))
            for key in ("ids", "source", "y", "added")
        )
    ):
        raise ValueError("Provide the same development pool via repartition()")
    runs, predictions = [], []
    for index, data in enumerate([first] if second is None else [first, second]):
        for seed in seeds:
            result, pair = stratified(data, seed, index == 0 and seed == 42, cfg)
            result["partition"] = index + 1
            runs.append(result)
            predictions.append(pair)
    before, after = np.stack(predictions, axis=1)
    return {"eda": describe(first), "runs": runs, "shared_changes": changes(first.y, before, after)}


def run_grouped(data, seeds=SEEDS, cfg=FULL, draws=10000):
    if not data.grouped:
        raise ValueError("Expected grouped data")
    old = ~data.added
    y = data.y[old]
    runs, predictions = [], []
    for seed in seeds:
        outputs, trace = {}, []
        for expand in (False, True):
            for f, (train, hold) in enumerate(data.splits(expand)):
                log = {}
                trace.append({"fold": f, "expanded": expand, "online_ce": log})
                batch = fit_arm(data, "GAF", train, hold, seed, cfg, log)
                if expand:
                    batch.update(
                        fit_arm(data, "AF", train, hold, seed, cfg, log, extras=("direct",))
                    )
                else:
                    batch = {"original": batch["GAF"]}
                insert(outputs, batch, hold, len(old))
        values = {k: v[old] for k, v in outputs.items()}
        labels = {k: v.argmax(1) for k, v in values.items()}
        predictions.append(labels)
        pairs = {key: changes(y, labels["AF"], labels[key]) for key in ("GAF", "direct")}
        pairs["expansion"] = changes(y, labels["original"], labels["GAF"])
        runs.append(
            {
                "seed": seed,
                "folds": trace,
                "scores": summarize(y, values),
                "changes_from_AF": {k: pairs[k] for k in ("GAF", "direct")},
                "expansion": pairs["expansion"],
            }
        )

    def stacked(key):
        return np.stack([p[key] for p in predictions])

    intervals = {
        k: cluster_interval(
            y, data.fold[old], data.group[old], stacked(k), stacked("direct"), draws
        )
        for k in ("AF", "GAF")
    }
    return {
        "original_counts": np.bincount(y, minlength=K).tolist(),
        "expanded_counts": np.bincount(data.y, minlength=K).tolist(),
        "runs": runs,
        "direct_minus": intervals,
    }
