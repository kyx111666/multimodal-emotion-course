"""An explicit development manifest. Metadata is never a model input."""

from dataclasses import dataclass, replace

import numpy as np
import torch

K = 7
BRANCHES = "FGA"
ARMS = ("G", "A", "F", "GA", "GF", "AF", "GAF")


@dataclass
class Stream:
    x: torch.Tensor
    valid: torch.Tensor
    time: torch.Tensor

    def take(self, rows):
        return Stream(self.x[rows], self.valid[rows], self.time[rows])

    def pool(self, values=None):
        x = self.x.double() if values is None else values
        mask = self.valid

        def average(v, m):
            clean = v.masked_fill(~m.unsqueeze(-1), 0)
            return clean.sum(1) / m.sum(1).clamp_min(1).unsqueeze(-1)

        if mask.ndim == 3:  # equal weight per time, regardless of track count
            x = average(x, mask)
            mask = mask.any(1)
        return average(x, mask), mask.any(1)


@dataclass
class Development:
    ids: np.ndarray
    y: np.ndarray
    source: np.ndarray
    fold: np.ndarray
    group: np.ndarray
    added: np.ndarray
    streams: dict[str, Stream]
    grouped: bool

    @property
    def dimensions(self):
        return {k: v.x.shape[-1] for k, v in self.streams.items()}

    def splits(self, expand=False):
        if expand and not self.grouped:
            raise ValueError("Expansion requires group isolation")
        for f in range(5):
            hold = self.fold == f
            train = ~hold & (expand | ~self.added)
            test = hold & ~self.added
            if not test.any() or np.unique(self.y[train]).size != K:
                raise ValueError("Empty evaluation or incomplete training classes")
            if self.grouped and np.intersect1d(self.group[train], self.group[test]).size:
                raise ValueError("Source group leakage")
            yield np.flatnonzero(train), np.flatnonzero(test)


def parse(a, grouped):
    fields = {"id", "dev", "y", "source", "fold", "group", "added"}
    expected = fields | {k + s for k in BRANCHES for s in ("", "_mask", "_time")}
    if set(a) != expected:
        raise ValueError("Invalid manifest fields")
    n = len(a["y"])
    for name in fields:
        dtype = "b" if name in {"dev", "added"} else "iu"
        if a[name].shape != (n,) or a[name].dtype.kind not in dtype:
            raise ValueError("Invalid metadata column")
    if not a["dev"].all() or len(np.unique(a["id"])) != n:
        raise ValueError("Expected unique development rows only")
    if not np.array_equal(np.unique(a["fold"]), np.arange(5)):
        raise ValueError("Expected five numbered folds")
    if not np.array_equal(np.unique(a["y"]), np.arange(K)):
        raise ValueError("Expected labels 0 through 6")
    if grouped:
        pairs = np.column_stack([a["group"], a["fold"]])
        if (a["group"] < 0).any() or len(np.unique(pairs, axis=0)) != len(np.unique(a["group"])):
            raise ValueError("Every source group must belong to exactly one fold")
    elif a["added"].any():
        raise ValueError("Stratified protocol accepts original rows only")

    streams = {}
    for key in BRANCHES:
        x, m, t = a[key], a[key + "_mask"], a[key + "_time"]
        if (
            x.ndim != (4 if key == "F" else 3)
            or x.shape[0] != n
            or min(x.shape) < 1
            or m.shape != x.shape[:-1]
            or t.shape != m.shape
            or m.dtype.kind != "b"
            or x.dtype.kind != "f"
            or t.dtype.kind != "f"
        ):
            raise ValueError("Invalid token, mask or timestamp shape/type")
        x, t = x.astype("float32", copy=False), t.astype("float32", copy=False)
        if not np.isfinite(x).all() or not np.isfinite(t).all():
            raise ValueError("Nonfinite features or timestamps")
        streams[key] = Stream(*(torch.from_numpy(v) for v in (x, m, t)))
    data = Development(
        a["id"],
        a["y"].astype(int),
        a["source"],
        a["fold"],
        a["group"],
        a["added"],
        streams,
        grouped,
    )
    list(data.splits())
    return data


def load(path, grouped):
    with np.load(path, allow_pickle=False) as archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError("Duplicate fields")
        return parse(dict(archive), grouped)


def repartition(data, path):
    if data.grouped:
        raise ValueError("No second partition in grouped protocol")
    with np.load(path, allow_pickle=False) as split:
        if sorted(split.files) != ["fold", "id"] or not np.array_equal(split["id"], data.ids):
            raise ValueError("Inconsistent row order")
        fold = split["fold"]
    if (
        fold.shape != data.fold.shape
        or fold.dtype.kind not in "iu"
        or not np.array_equal(np.unique(fold), np.arange(5))
    ):
        raise ValueError("Invalid second fold assignment")
    if np.unique(np.stack([fold, data.fold]), axis=1).shape[1] == 5:
        raise ValueError("Duplicate partition")
    alternate = replace(data, fold=fold)
    list(alternate.splits())
    return alternate


def synthetic(grouped=False):
    """Five folds of artificial Gaussian sequences with missing tracks."""
    rng = np.random.default_rng(73)
    copies = 5 if grouped else 4
    n = 5 * K * copies
    i = np.arange(n)
    y = i % K
    fold = i // (K * copies)
    repeat = i // K % copies
    a = {
        "id": i,
        "y": y,
        "dev": np.ones(n, bool),
        "source": repeat % 2,
        "fold": fold,
        "group": fold * K + y,
        "added": repeat == 4,
    }
    for key, width in zip(BRANCHES, (9, 6, 8)):
        shape = (n, 2, 3) if key == "F" else (n, 3)
        signal = rng.normal(size=(K, width))[y].reshape(n, -1, width)
        a[key] = (rng.normal(size=(n, int(np.prod(shape[1:])), width)) + 0.25 * signal).reshape(
            *shape, width
        )
        a[key + "_mask"] = rng.random(shape) > 0.15
        a[key + "_time"] = np.broadcast_to(np.arange(3.0), shape).copy()
    a["F_mask"][::11] = False
    return a


def class_weights(y):
    counts = np.bincount(y, minlength=K)
    if not counts.all():
        raise ValueError("Fit partition lacks a class")
    w = counts**-0.5
    return w / w.mean()


def describe(data):
    result = {"counts": np.bincount(data.y, minlength=K).tolist()}
    for key, stream in data.streams.items():
        vectors, valid = stream.pool()
        x = vectors[valid].numpy()
        info = {"missing": int((~valid).sum()), "missing_rate": float((~valid).double().mean())}
        if len(x):
            x -= x.mean(0)
            energy = np.square(x).sum()
            if energy > 0:
                info["effective_rank"] = float(energy**2 / np.square(x.T @ x).sum())
                for name in ("source", "y"):
                    groups = getattr(data, name)[valid.numpy()]
                    blocks = (x[groups == g] for g in np.unique(groups))
                    between = sum(len(b) * np.square(b.mean(0)).sum() for b in blocks)
                    info["eta2_" + name] = float(between / energy)
        result[key] = info
    return result
