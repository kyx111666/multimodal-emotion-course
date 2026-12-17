"""Post-hoc counts on aligned out-of-fold predictions. No model fitting."""
import numpy as np


def track_table(source, valid):
    """Count videos for each (source, number of valid tracks)."""
    source = np.asarray(source)
    valid = np.asarray(valid, dtype=bool)
    assert source.ndim == 1 and valid.shape == (len(source), 3)
    return {int(s): np.bincount(valid[source == s].sum(1), minlength=4)
            for s in np.unique(source)}


def changes(y, before, after, mask):
    """Predictions are seed x video x class. Return per-seed counts."""
    y = np.asarray(y)
    assert before.shape == after.shape and before.ndim == 3
    assert before.shape[1:] == (len(y), 7)
    for p in (before, after):
        assert np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(2), 1)
    hit = before.argmax(2) == y
    new = after.argmax(2) == y
    mask = np.broadcast_to(np.asarray(mask, dtype=bool), hit.shape)
    return {name: (mask & condition).sum(1) for name, condition in (
        ('n', mask), ('baseline', hit), ('joint', new),
        ('corrected', ~hit & new), ('damaged', hit & ~new))}


def net_by_gap(y, af, gaf, group, fold, draws=10000, seed=42):
    """Return gains per 100, their difference, and paired percentile intervals."""
    changes(y, af, gaf, True)
    group, fold = np.asarray(group), np.asarray(fold)
    assert group.shape == fold.shape == (len(y),)
    assert len(set(zip(group, fold))) == len(set(group))
    gap = np.diff(np.sort(af, axis=2)[:, :, -2:], axis=2)[:, :, 0]
    low = gap <= .5
    delta = (gaf.argmax(2) == y).astype(int) - (af.argmax(2) == y)
    stats = np.stack([low, delta * low, ~low, delta * ~low], axis=2).sum(0)
    def rates(rows):
        if np.any(rows[..., [0, 2]] == 0):
            raise ValueError('Empty margin stratum in sample or resample')
        a, b = rows[..., 1] / rows[..., 0], rows[..., 3] / rows[..., 2]
        return 100 * np.stack([a, b, a - b], axis=-1)
    blocks = []
    for k in np.unique(fold):
        ids, index = np.unique(group[fold == k], return_inverse=True)
        block = np.zeros((len(ids), 4), dtype=np.int64)
        np.add.at(block, index, stats[fold == k])
        blocks.append(block)
    rng = np.random.default_rng(seed)
    sample = np.zeros((draws, 4), dtype=np.int64)
    for start in range(0, draws, 100):
        batch = sample[start:start+100]
        for block in blocks:
            n, m = len(block), len(batch)
            ix = rng.integers(n, size=(m, n)) + np.arange(m)[:, None] * n
            weights = np.bincount(ix.ravel(), minlength=m*n).reshape(m, n)
            batch += weights @ block
    return rates(stats.sum(0)), np.quantile(rates(sample), [.025, .975], axis=0)


if __name__ == '__main__':
    rng = np.random.default_rng(17)
    y = rng.integers(0, 7, 500)
    x = rng.dirichlet(np.ones(7), (3, len(y)))
    x[:, ::2] = np.eye(7)[y[::2]]
    valid = rng.random((len(y), 3)) > .5
    table = track_table(np.arange(len(y)) % 3, valid)
    assert sum(t.sum() for t in table.values()) == len(y)
    out = changes(y, x, x, ~valid.any(1))
    assert np.all(out['n'] == sum(t[0] for t in table.values()))
    assert not (out['corrected'] + out['damaged']).any()
    grp = np.arange(len(y)) // 2
    point, ci = net_by_gap(y, x, x, grp, grp % 5, draws=201)
    assert not point.any() and not ci.any()
    print('PASS subgroup counts and paired intervals')
