"""Third layer of the larger versions. Each function gives the log probabilities of the ten classes for the galaxies q,
from the labelled galaxies r with the classes y.
    more_features(answers, contrast, strength, weights, r, q, y)
    more_targets(answers, named, contrast, strength, weights, r, q, y)
    full_design(answers, named, contrast, strength, weights, panel, light, r, q, y)
Each other input holds every galaxy, as the mean of its three views. answers and strength come from votes.predict,
contrast from votes.contrasts, and weights is an entry of the model of votes.py. named holds the features of named.py.
panel holds exact.predict of each view (galaxies, 3, 110). light(fit, new, y) is the classifier of light.py."""

import numpy as np
from numpy import arange, clip, column_stack, exp, log, maximum, sqrt, zeros
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, log_softmax, logsumexp, softmax

from .page import MIX, NO, SLOPE, TREE, YES, learned
from .votes import CAMPAIGNS, GALAXIES, SIDES, columns, support

EDGES = 0, 22, 430, 1168, 1330, 1367, 2325, 3376
PROFILE, RINGS, WINDING, ISLANDS, COMPANIONS, SPIRAL, SYMMETRY = FAMILIES = [*map(slice, EDGES[:-1], EDGES[1:])]
# Families of features that the GP classifier reads for each question of the tree, next to the votes.
READS = [(ISLANDS, COMPANIONS, SPIRAL, SYMMETRY)] * 2 + [(RINGS, WINDING), (PROFILE,), (PROFILE,)]
READS += [(PROFILE, RINGS, SYMMETRY)] * 2 + [(PROFILE, WINDING, SPIRAL, SYMMETRY), (WINDING, SPIRAL, SYMMETRY)]
SHARE = {k: v / sum(GALAXIES.values()) for k, v in GALAXIES.items()}
ASKED = [[k for k in CAMPAIGNS if columns(k, q, a) and columns(k, q, b)] for q, a, b in SIDES]
FIRST, SECOND = np.triu_indices(10, 1)
DUELS = np.array([(arange(10) == b) * 1 - (arange(10) == a) for a, b in zip(FIRST, SECOND)])


def halves(n, total):
    """Each half of the labelled galaxies answers for the other. All of them answer for the new galaxies."""
    left, right = np.array_split(arange(n), 2)
    return (right, left), (left, right), (arange(n), arange(n, total))


def folds(rows, n, total):
    """Rows for the fit and rows to answer: five folds of the labelled galaxies, then the new galaxies."""
    return [(rows[rows % 5 != f], rows[rows % 5 == f]) for f in range(5)] + [(rows, arange(n, total))]


def signed(z, yes, floor=0.18):
    """Centre and scale a contrast with the yes and the no galaxies among the first rows."""
    a, b = z[: len(yes)][yes], z[: len(yes)][~yes]
    high, low = (a.sum() + 0.5) / (len(a) + 1), (b.sum() - 0.5) / (len(b) + 1)
    return np.tanh((z - (high + low) / 2) / max(floor, (high - low) / 2))


def evidence(strength, yes, weights):
    """Answer from the chances of five ranges of strength: the expected log ratio of the two sides."""
    p, lean = strength[..., 3:] + 0.01, arange(1, 6) ** 2 / 55
    p = p / p.sum(2, keepdims=True)
    a, b = ((p[: len(yes)][k].sum(0) + v) / (k.sum() + 1) for k, v in ((yes, lean), (~yes, lean[::-1])))
    return signed((p * log(a / b)).sum(2) @ weights, yes, 0.15)


def cross(answer, y, total):
    """Nine answers for each galaxy, from the labelled galaxies that each question concerns."""
    out = zeros((total, 9))
    for fit, test in halves(len(y), total):
        for j, side in enumerate(TREE[:, y[fit]]):
            if side.any():
                out[test, j] = answer(j, np.r_[fit[side != 0], test], side[side != 0] < 0)[-len(test) :]
    return out


def tree(term, answers, y):
    """Mix the odds of the classes with the answers: the mean of 36 settings, weighted by their fit to the labels."""
    out = zeros((len(term), 10))
    for answer, side, yes, no in zip(answers.T, TREE[:, y], YES, NO):
        use, odds = side != 0, logsumexp(term[:, yes], 1) - logsumexp(term[:, no], 1)
        logits = odds[:, None] * (1 - MIX) + answer[:, None] * MIX * SLOPE
        loss = np.logaddexp(0, side[use, None] * logits[: len(y)][use]).sum(0)
        p = (expit(logits) * softmax(-loss)).sum(1, keepdims=True).clip(1e-9, 1 - 1e-9)
        out[:, yes], out[:, no] = out[:, yes] + log(p), out[:, no] + np.log1p(-p)
    return out


def priors(contrast, strength, weights, y):
    """Answers from the predicted votes. The labelled galaxies set only their zero point and scale."""

    def answer(j, rows, yes):
        return signed(contrast[rows, j], yes) if j < 7 else evidence(strength[rows, j - 7], yes, weights[j - 7])

    return cross(answer, y, len(contrast))


def more_features(answers, contrast, strength, weights, r, q, y):
    votes = np.hstack([*answers.values()])
    votes, contrast, strength = (v[np.r_[r, q]].astype(float) for v in (votes, contrast, strength))
    term = zeros((len(votes), 10))
    for fit, test in halves(len(y), len(votes)):
        rows = np.r_[fit, test]
        term[test] = learned(votes[rows], votes[rows], contrast[rows], y[fit])[0]
    return tree(term, priors(contrast, strength, weights, y), y)[len(y) :]


def standard(x, n):
    return clip((x - x[:n].mean(0, dtype=float)) / maximum(x[:n].std(0, dtype=float), 1e-6), -5, 5).astype("f4")


def ranks(x, n):
    """Number of 15 quantiles of the first n rows below each value."""
    cuts = np.sort(x[:n], 0)[n * arange(1, 16) // 16]
    return standard(sum((x > c) + 0.5 * (x == c) for c in cuts), n)


def near(x, n):
    norm = (x * x).sum(1)
    return exp(-0.5 * maximum(norm[:, None] + norm[:n] - 2 * x @ x[:n].T, 0) / x.shape[1])


def ridge(k, fit, test, target, noise=0.1):
    a = k[np.ix_(fit, fit)].astype(float)
    a.flat[:: len(a) + 1] += noise
    return k[np.ix_(test, fit)] @ cho_solve(cho_factor(a), target)


def balance(yes):
    return 0.1 * sqrt(2 * np.where(yes, yes.mean(), 1 - yes.mean()))


def paths(x, signs):
    """Log probability of each class: the sum over the questions, or over the duels, that concern it."""
    return np.where(signs, -np.logaddexp(0, x[..., None] * signs), 0).sum(1)


def calibrated(x, fn, y, grid=2.0 ** arange(-2, 6.01, 0.25)):
    """Multiply the scores by the factor with the lowest log loss on the held-out labelled galaxies."""
    n = len(y)
    return fn(x[n:] * grid[np.argmin([-fn(x[:n] * t)[arange(n), y].mean() for t in grid])])


def tables(v, campaign, j):
    """Evidence of one campaign for the two sides of a question."""
    a, b = (support(v, campaign, columns(campaign, SIDES[j][0], k)) for k in SIDES[j][1:])
    return column_stack([a, b, a / (a + b + 0.01), a - b])


def shape(answers, named, contrast, y):
    """GP classifier on the predicted votes and seven families of features. The first len(y) rows are labelled."""
    n, total, votes, pairs = len(y), len(contrast), 0, {}
    for name, v in answers.items():
        pairs[name] = np.triu_indices(sum(len(a.split()) for a in CAMPAIGNS[name].values()))
        for x in (standard(part, n) for part in np.split(v, [len(pairs[name][0])], 1)):
            votes = votes + SHARE[name] / 4 * (near(x, n) + x @ x[:n].T / x.shape[1])
    mixed = 0.8 * votes
    for x in (named[:, k] for k in FAMILIES):
        mixed = mixed + 0.2 / 7 * near((standard(x, n) + ranks(x, n)) / 2, n)
    ten, duel, nine = zeros((total, 10)), zeros((total, 45)), zeros((total, 9))
    for fit, test in folds(arange(n), n, total):
        target = np.eye(10)[y[fit]]
        ten[test] = ridge(votes, fit, test, target - target.mean(0)) + target.mean(0)
        for j, (a, b) in enumerate(zip(FIRST, SECOND)):
            use = fit[(y[fit] == a) | (y[fit] == b)]
            yes = y[use] == a
            duel[test, j] = yes.any() * 1 - (~yes).any()
            if yes.any() and not yes.all():
                duel[test, j] = ridge(mixed, use, test, 2 * yes - 1, balance(yes))
    del votes, mixed
    for j, side in enumerate(TREE[:, y]):
        use = np.flatnonzero(side)
        if not len(use):
            continue
        rows, m, place = np.r_[use, arange(n, total)], len(use), np.full(total, -1)
        place[rows] = arange(len(rows))
        k, share = 0, sum(SHARE[name] for name in ASKED[j])
        for family in READS[j]:
            k = k + 0.25 / len(READS[j]) * near(standard(named[rows, family], m), m)
        for name, v in answers.items():
            k = k + SHARE[name] / 4 * near(standard(v[rows], m), m)
            if name in ASKED[j]:
                sides = [i for answer in SIDES[j][1:] for i in columns(name, SIDES[j][0], answer)]
                pair = np.flatnonzero(np.isin(pairs[name], sides).any(0))
                for x in (v[np.ix_(rows, pair)], tables(v[rows], name, j)):
                    k = k + SHARE[name] / (4 * share) * near(standard(x, m), m)
        for fit, test in folds(use, n, total):
            yes = side[fit] < 0
            prior = signed(contrast[np.r_[fit, test], j], yes)
            nine[test, j] = prior[len(fit) :]
            if yes.any() and not yes.all() and len(test):
                nine[test, j] += ridge(k, place[fit], place[test], 2 * yes - 1 - prior[: len(fit)], balance(yes))
    ten = calibrated(ten, lambda x: log_softmax(x, 1), y)
    duel = calibrated(duel, lambda x: log_softmax(paths(x, DUELS), 1), y)
    return log_softmax((ten + duel) / 4 + calibrated(nine, lambda x: paths(x, TREE), y) / 2, 1)


def shapes(answers, named, contrast, y):
    term = zeros((len(contrast), 10))
    for fit, test in halves(len(y), len(contrast)):
        rows = np.r_[fit, test]
        term[test] = shape({k: v[rows] for k, v in answers.items()}, named[rows], contrast[rows], y[fit])
    return term


def more_targets(answers, named, contrast, strength, weights, r, q, y):
    ids = np.r_[r, q]
    answers, contrast = {k: v[ids] for k, v in answers.items()}, contrast[ids]
    return tree(shapes(answers, named[ids], contrast, y), priors(contrast, strength[ids], weights, y), y)[len(y) :]


def scaled(x, n):
    """Scale each column with the first n rows. A third axis holds the views, which share the scale."""
    ref = x[:n].reshape(-1, x.shape[-1]).astype(float)
    z = np.arcsinh((x - ref.mean(0)) / maximum(ref.std(0), 1e-6)).reshape(len(x), -1)
    return (z / sqrt(z.shape[1])).astype("f4")


def kernel(x, n):
    norm, dot = (x * x).sum(1), x @ x[:n].T
    return 0.5 * (dot + exp(-0.5 * maximum(norm[:, None] + norm[:n] - 2 * dot, 0)))


def correct(term, panel, y):
    """One Newton step of a regression of the ten scores, and of two contrasts of the spiral classes, on the panel."""
    p, n, contrasts = exp(term), len(y), np.array([[2, -1, -1], [0, 1, -1]]) / sqrt([[6], [2]])
    general, *arms = (scaled(v, n) for v in np.split(panel.mean(1), [78, 86], 1))
    slopes = zeros((len(term), 10, 796))
    for c in range(10):
        slopes[:, c, 78 * c : 78 * c + 78] = general / sqrt(2)
    for x, start, signs in zip(arms, (780, 788), contrasts):
        slopes[:, 5:8, start : start + 8] = 0.5 * p[:, 5:8].sum(1)[:, None, None] * signs[:, None] * x[:, None]
    a, w = slopes[:n], p[:n, :, None]
    mean, error = (a * w).sum(1), np.eye(10)[y][..., None] - w
    a, rhs = a.reshape(-1, 796), (a * error).sum((0, 1))
    beta = cho_solve(cho_factor((a * w.reshape(-1, 1)).T @ a - mean.T @ mean + 0.5 * np.eye(796)), rhs)
    return log_softmax(term + slopes @ beta, 1)


def full_design(answers, named, contrast, strength, weights, panel, light, r, q, y):
    ids, n = np.r_[r, q], len(y)
    answers, named, contrast, strength, panel = (
        {k: v[ids] for k, v in answers.items()}, *(v[ids] for v in (named, contrast, strength, panel)))
    general, arms, total = panel[:, :, :78], (panel[:, :, 78:94] + panel[:, :, 94:]) / 2, len(ids)
    facts = [column_stack([tables(answers[k], k, j) for k in ASKED[j]]) for j in range(9)]
    context = []
    for question in ("smooth", "edge", "spiral", "size", "arms"):
        v = general[:, :, columns("desi", question)]
        v = np.concatenate([v, maximum(0, 1 - v.sum(2, keepdims=True))], 2) / maximum(1, v.sum(2, keepdims=True))
        context.append(sqrt(v))
    context = np.concatenate(context, 2)

    def answer(j, rows, yes):
        """A GP on the departures from the prior answer, with unit noise variance."""
        m, full, cols = len(yes), general[rows], columns("desi", SIDES[j][0])
        cols, own = cols + [k + 34 for k in cols], scaled(facts[j][rows], m)
        rest = column_stack([scaled(v[rows], m) for i, v in enumerate(facts) if i != j]) / sqrt(np.float32(8))
        if j < 7:
            start, sets = signed(contrast[rows, j], yes), [full.mean(1), full.mean(1)[:, cols]]
        else:
            bars, arm = strength[rows, j - 7], arms[rows, :, 8 * j - 56 : 8 * j - 48]
            start = evidence(bars, yes, weights[j - 7]) + evidence(arm.mean(1, keepdims=True), yes, np.ones(1))
            own = column_stack([own, scaled(bars.reshape(len(rows), -1), m)]) / sqrt(np.float32(2))
            around = context[rows] - context[rows].mean(1, keepdims=True)
            joint = (arm - arm.mean(1, keepdims=True)).transpose(0, 2, 1) @ around / 3
            start, sets = start / 2, [full, full[:, :, cols], arm, joint.reshape(len(rows), -1)]
        k = 0.375 * kernel(own, m) + 0.125 * kernel(rest, m)
        for v in sets:
            k += 0.5 / len(sets) * kernel(scaled(v, m), m)
        return start + ridge(k, arange(m), arange(len(rows)), 2 * yes - 1 - start[:m], 1)

    first, second = zeros((total, 10)), shapes(answers, named, contrast, y)
    for fit, test in halves(n, total):
        first[test] = light(ids[fit], ids[test], y[fit])
    mixtures = [log_softmax(first + w * (second - first), 1) for w in arange(11) / 10]
    term = mixtures[np.argmin([-v[arange(n), y].mean() for v in mixtures])]
    return correct(tree(term, cross(answer, y, total), y), panel[:, :, :94], y)[n:]
