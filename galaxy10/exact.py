"""Second set of GPs of the full design. They keep every galaxy of the fit as an example, with votes of Galaxy Zoo DESI.
    model = fit(named, pairs, votes, field)
    votes110 = predict(model, named, pairs)
named holds the 5496 features of named.py and pairs the 14688 of ridges.py, each measured with the sky mask of its view.
votes holds the counts of the 34 answers in the order of votes.CAMPAIGNS["desi"]. field holds one integer for each
galaxy, the same for galaxies within one arcminute. The 110 predictions of a view are 34 vote fractions, their squares,
the chances of the ten classes, and four sets of eight numbers for the bar, the winding, the bar and the winding."""

import numpy as np
from numpy import arange, clip, column_stack, exp, maximum, sqrt
from scipy.linalg import cho_factor, cho_solve

from .votes import columns, strengths, targets

FAMILIES = 22, 408, 738, 162, 37, 958, 1051, 224, 288, 304, 1304
WIDTH = np.repeat(sqrt(np.float32(FAMILIES)) * sqrt(np.float32(11)), FAMILIES)
SETS = slice(0, 5496), slice(5496, 13272), slice(13272, 20184)  # features, pairs of ridges, directions of the pairs


def scaled(raw, model):
    z = np.arcsinh(clip((raw - model["mean"]) / model["spread"], -12, 12))
    z[:, SETS[0]] /= WIDTH
    for k in SETS[1:]:
        z[:, k] /= sqrt(np.float32(k.stop - k.start))
    return z


def kernel(a, b):
    dot = a @ b.T
    return 0.5 * (dot + exp(-maximum((a * a).sum(1)[:, None] + (b * b).sum(1) - 2 * dot, 0)))


def solve(k, y):
    """GP with noise variance 0.25 and a free intercept, in the last row."""
    a = np.array(k, float, order="F")
    a.flat[:: len(a) + 1] += 0.25
    w = cho_solve(cho_factor(a, overwrite_a=True), column_stack([y, np.ones(len(y))]))
    intercept = w[:, :-1].sum(0) / w[:, -1].sum()
    return np.vstack([w[:, :-1] - w[:, [-1]] * intercept, intercept])


def relevance(x, y, field, width=1024):
    """Scale of each feature for the bar: the slopes that two fits to separate parts of the sky agree on."""
    names, inverse, size = np.unique(field, return_inverse=True, return_counts=True)
    order, part = np.random.default_rng(463893).permutation(len(names)), np.empty(len(names), int)
    start = np.cumsum(size[order]) - size[order]
    part[order] = (start >= width) * 1 + (start >= (len(x) + width) // 2)
    test, *halves = (x[part[inverse] == i] for i in range(3))
    slopes = []
    for ref, target in zip(halves, (y[part[inverse] == i] for i in (1, 2))):
        w = solve(kernel(ref, ref), target)[:-1, 0]
        near = exp(-maximum((test * test).sum(1)[:, None] + (ref * ref).sum(1) - 2 * (test @ ref.T), 0)) * w
        slopes.append(0.5 * w @ ref + near @ ref - test * near.sum(1, keepdims=True))
    effect, base = (slopes[0] * slopes[1]).mean(0).clip(min=0), np.repeat(1 / (11 * np.array(FAMILIES)), FAMILIES)
    return sqrt(0.5 * (base + effect / effect.sum()) / base).astype("f4")


def basis(raw):
    spread = maximum(raw.std(0, dtype=float).astype("f4"), 1e-5)
    model = dict(mean=raw.mean(0, dtype=float).astype("f4"), spread=spread)
    return model | dict(x=scaled(raw, model))


def chosen(votes):
    """The example galaxies: those with votes for the bar and the winding, and galaxies of every kind."""
    enough = [votes[:, columns("desi", k)].sum(1) >= 5 for k in ("bar", "winding")]
    order = np.random.default_rng(818407).permutation(np.flatnonzero(np.all(enough, 0)))
    arms, check = np.split(order, [len(order) * 4 // 5])
    return arms, np.random.default_rng(110219).permutation(np.setdiff1d(arange(len(votes)), check))[:49152]


def fit(named, pairs, votes, field, rows=None):
    """rows lists the galaxies that named and pairs hold, if these are only the example galaxies."""
    arms, whole = chosen(votes)
    a, b = (arms, whole) if rows is None else (np.searchsorted(rows, k) for k in (arms, whole))
    general, special = basis(named[b]), basis(column_stack([named[a], pairs[a]]))
    z = votes[whole] / votes[whole, :3].sum(1, keepdims=True)
    y = column_stack([z, z**2, targets(votes[whole], "desi", False)[:, 34:]])
    general["weights"] = solve(kernel(general["x"], general["x"]), y)
    y, x = np.hstack([strengths(votes[arms], "desi", k)[0] for k in ("bar", "winding")]), special["x"]
    k, pair, direction = (kernel(x[:, i], x[:, i]) for i in SETS)
    special["scale"] = relevance(x[:, SETS[0]], y[:, :1], field[arms])
    scaling = x[:, SETS[0]] * special["scale"]
    special["weights"] = np.hstack([
        solve(0.5 * k + 0.25 * pair + 0.25 * direction, y[:, :8]), solve(0.5 * (k + pair), y)[:, 8:],
        solve(kernel(scaling, scaling), y[:, :8]), solve(k, y)[:, 8:]])
    return dict(general=general, special=special)


def predict(model, named, pairs):
    general, special = model["general"], model["special"]
    z, x = scaled(column_stack([named, pairs]), special), special["x"]
    k, pair, direction = (kernel(z[:, i], x[:, i]) for i in SETS)
    scaling = kernel(z[:, SETS[0]] * special["scale"], x[:, SETS[0]] * special["scale"])
    kernels = 0.5 * k + 0.25 * pair + 0.25 * direction, 0.5 * (k + pair), scaling, k
    out = [(kernel(scaled(named, general), general["x"]), general["weights"])]
    out += zip(kernels, np.hsplit(special["weights"], 4))
    return column_stack([clip(a @ w[:-1] + w[-1], 0, 1) for a, w in out])
