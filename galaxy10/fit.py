"""Fit of the first two layers of page.py to the votes of Galaxy Zoo DESI. It reads no class label.
    model = fit(x, votes, train, pool, m=256)
    np.savez("classifier.npz", **model)
x holds the 5496 features of named.py for every galaxy of the vote set, and votes its 34 vote fractions in the
order of QUESTIONS. train lists the rows of the fit. pool lists the rows that set the scale of the features and
supply the m example galaxies. m = 1024 gives classifier_1024.npz."""

import numpy as np
from numpy import arange, argmax, clip, exp, maximum, sqrt, where, zeros
from scipy.linalg import blas, eigh, lapack

QUESTIONS = dict(
    smooth_or_featured="smooth featured artifact", edge_on="yes no", spiral_arms="yes no", bar="strong weak no",
    bulge_size="dominant large moderate small none", how_rounded="round in_between cigar",
    edge_on_bulge="boxy none rounded", winding="tight medium loose", arm_count="1 2 3 4 more cannot_tell",
    merging="none minor_disturbance major_disturbance merger")
WIDTHS = 22, 408, 738, 162, 37, 958, 1051, 224, 288, 304, 1304  # features of each family of named.py

# The 16 vote sums. Half of the middle answer of the bar and of the winding goes to each side.
ANSWERS = [30], [31, 32], [33], [0], [1], [15], [16], [17], [3], [4], [18, 20], [19], [7], [9], [21], [23]
SUMS = np.array([np.isin(arange(34), k) for k in ANSWERS], float)
SUMS[12:14, 8] = SUMS[14:16, 22] = 0.5


def vote_class(votes):
    """The class to which the majority of the votes leads, down the tree of questions."""
    s, tight = votes @ SUMS.T, votes[:, 21] >= maximum(votes[:, 22], votes[:, 23])
    out = where(votes[:, 7] + votes[:, 8] > votes[:, 9], 5, where(tight, 6, 7))
    out = where(s[:, 8] > s[:, 9], where(s[:, 10] > s[:, 11], 9, 8), out)
    out = where(s[:, 3] > s[:, 4], 2 + argmax(s[:, 5:8], 1), out)
    return where(s[:, 1] + s[:, 2] > s[:, 0], where(s[:, 2] >= s[:, 1], 1, 0), out)


def kernel(a, b):
    dot, norm = a @ b.T, np.einsum("ij,ij->i", a, a)[:, None] + np.einsum("ij,ij->i", b, b)
    return 0.5 * (dot + exp(-maximum(norm - 2 * dot, 0)))


def forward(h, c, steps):
    """Add one column at a time, the one that most lowers the penalised squared error with normal equations h and c."""
    d, rest, order, u = h.diagonal().copy(), c.copy(), [], zeros((len(h), steps), order="F")
    for i in range(steps):
        score = np.einsum("ij,ij->i", rest, rest) / d
        score[order] = -np.inf
        order.append(j := score.argmax())
        u[:, i] = v = (h[:, j] - u[:, :i] @ u[j, :i]) / sqrt(d[j])
        rest -= v[:, None] * (rest[j] / sqrt(d[j]))
        d -= v**2
        d[j] = np.inf
    return np.array(order)


def targets(votes):
    """The vote sums, the weight of each galaxy (the ten classes count equally), and the weighted mean and spread."""
    kind, t = vote_class(votes), votes @ SUMS.T
    w = 1 / np.bincount(kind, minlength=10)[kind]
    w /= w.mean()
    mean = (w[:, None] * t).mean(0)
    return t, w, mean, sqrt((w[:, None] * (t - mean) ** 2).mean(0))


def select(z, votes, n=256):
    """The n features that best predict the vote sums in a linear fit, in the order of their choice."""
    (t, w, mid, spread), rows = targets(votes), np.split(arange(len(z)), arange(8192, len(z), 8192))
    mean, h, c = sum(w[i] @ z[i].astype(float) for i in rows) / len(z), np.eye(z.shape[1]) * 0.25, 0
    for i in rows:
        u = z[i] - mean
        uw = u * w[i, None]
        h, c = h + uw.T @ u, c + uw.T @ ((t[i] - mid) / spread)
    return forward(h, c, n)


def process(z, votes, train, pool, m, candidates=4096, rank=10):
    """Sparse GP with unit noise variance on m example galaxies. It keeps rank directions of the predicted sums."""
    t, w, mid, spread = targets(votes[train])
    size = 1 / sqrt(np.mean(np.einsum("ij,ij->i", z[pool], z[pool])))
    z, kind = z * size, vote_class(votes[pool])
    first = np.concatenate([np.flatnonzero(kind == k)[: candidates // 10] for k in range(10)])
    rest = np.setdiff1d(arange(len(pool)), first)[: candidates - len(first)]
    x, z = z[pool[np.sort(np.r_[first, rest])]], z[train]
    a, b, total = zeros((candidates, candidates), order="F"), zeros((candidates, 16)), zeros(candidates)
    for i in range(0, len(z), 4096):
        p, v = kernel(z[i : i + 4096], x), w[i : i + 4096, None]
        b += p.T @ (v * t[i : i + 4096])
        total += (p * v).sum(0)
        p *= sqrt(v)
        a = blas.dsyrk(1.0, p.T, beta=1.0, c=a, trans=0, lower=1, overwrite_c=1)
    mean = total / len(z)
    a += np.tril(a, -1).T
    for i in range(0, candidates, 1024):
        a[i : i + 1024] += kernel(x[i : i + 1024], x) - len(z) * np.outer(mean[i : i + 1024], mean)
    a.flat[:: candidates + 1] += 1e-6
    b -= np.outer(total, mid)
    keep = np.sort(forward(a, b / spread, m))
    solution = lapack.dposv(a[np.ix_(keep, keep)], b[keep], lower=1)[1] / spread
    fitted = (b[keep] / spread).T @ solution
    axes = eigh(0.5 * (fitted + fitted.T))[1][:, -rank:]
    left, right = solution @ axes, axes.T * spread
    intercept = mid - (mean[keep] @ left) @ right
    return size, dict(examples=x[keep].astype("f4"), left=left, right=right, intercept=intercept)


def fit(x, votes, train, pool, m=256, n=256):
    scale, votes = np.repeat(sqrt(11.0 * np.array(WIDTHS)), WIDTHS), votes.astype(float)
    mean = x[pool].mean(0, dtype=float).astype("f4")
    spread = maximum(x[pool].std(0, dtype=float).astype("f4"), 1e-5)
    z = (np.arcsinh(clip((x - mean) / spread, -12, 12)) / scale).astype("f4")
    order = select(z[train], votes[train], n)
    size, model = process(z[:, order].astype(float), votes, train, pool, m)
    return dict(columns=order, mean=mean[order], spread=spread[order], scale=scale[order] / size, **model)
