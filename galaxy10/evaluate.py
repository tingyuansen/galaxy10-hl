"""Scores on Galaxy10 DECaLS with the label draws of the paper.
    python3 -m galaxy10.evaluate Galaxy10_DECals.h5                            the printed classifier
    python3 -m galaxy10.evaluate Galaxy10_DECals.h5 classifier_1024.npz        other values of the first two layers
    python3 -m galaxy10.evaluate Galaxy10_DECals.h5 FOLDER full_design         a larger version, fitted by refit.py
    python3 -m galaxy10.evaluate Galaxy10_DECals.h5 features.npy               linear probes of a network
features.npy holds the output of a network for the galaxies of data.LISTS, first train, then validation, then test.
The paper uses the mean output for the three views of page.py. The GZ Evo networks read each view enlarged 1.2 times
about its centre and resized to 224 x 224 pixels, with values from 0 to 1. The scores are those of tables/test.csv and
tables/test_questions.csv. Add --training to score galaxies of the training set, as in tables/training.csv.

Draw s labels the first N galaxies of numpy.random.default_rng(s).permutation of the training set. A probe has eight
settings. The validation set chooses one for each N and score. In --training the scored galaxies choose it. The run
time grows fast with N. Add --largest 512 at the end to stop at that N."""

import sys
import warnings
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.special import log_softmax, logsumexp
from threadpoolctl import threadpool_limits

from . import larger, page
from .data import LISTS, galaxy10

QUESTIONS = tuple("disturbance merger smooth cigar round edge bulge bar tight".split())
SCORES = "top1", "top2", "cross_entropy"


def read(model, image):
    """The features of the three views of an image, scaled for the second layer."""
    x = np.array([page.features(v, k) for k, v in enumerate(page.views(image))])
    return page.measure(model, x)


def classifier(model, images):
    """The predictions of the classifier of page.py as a function of the labelled rows, the new rows and the classes."""
    with Pool() as pool:
        z = np.array(pool.map(partial(read, model), images, 16))
    votes = np.mean([page.sums(model, z[:, k]) for k in range(3)], 0)
    return partial(page.predict, votes, z.mean(1).astype("f4"))


def part(folder, direct, images):
    return larger.measure(images, dict(np.load(folder / "bank.npz"))), larger.read(images) if direct else None


def version(folder, name, images):
    """The same for more_features, more_targets or full_design."""
    folder, full = Path(folder), name == "full_design"
    with Pool(initializer=threadpool_limits, initargs=(1,)) as pool:
        blocks = pool.map(partial(part, folder, full), np.array_split(images, len(images) // 64 + 1), 1)
    views3 = [{k: np.concatenate([b[0][v][k] for b in blocks]) for k in blocks[0][0][v]} for v in range(3)]
    fitted = [dict(np.load(folder / "model.npz"))]
    if full:
        f = np.load(folder / "second.npz")
        fitted.append({s: {k[len(s) + 1 :]: f[k] for k in f if k.startswith(s)} for s in ("general", "special")})
        fitted.append({k: np.concatenate([b[1][k] for b in blocks]) for k in blocks[0][1]})
    return partial(getattr(larger, name), views3, *fitted)


def ridge(x, target, new, penalty):
    middle, base = x.mean(0), target.mean(0)
    x = x - middle
    size = np.sqrt((x * x).sum(1).mean())
    x, dual = x / size, len(x) < x.shape[1]
    a, b = (x, target - base) if dual else (x.T, x.T @ (target - base))
    w = solve(a @ a.T + penalty * np.eye(len(a)), b, assume_a="pos")
    return base + (new - middle) / size @ (x.T @ w if dual else w)


def probes(x, r, q, y):
    """Three ridge regressions and five logistic regressions. Log probabilities (setting, galaxy, class)."""
    from sklearn.linear_model import LogisticRegression

    x, new, target, rows, out = x[r].astype(float), x[q].astype(float), np.eye(10)[y], np.arange(len(r)), []
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for penalty in (0.01, 0.1, 1):
            held = np.empty_like(target)
            for f in range(5):
                held[f::5] = ridge(x[rows % 5 != f], target[rows % 5 != f], x[f::5], penalty)
            grid = 2.0 ** np.arange(-2, 6.01, 0.25)
            t = grid[np.argmin([-log_softmax(t * held, 1)[rows, y].mean() for t in grid])]
            out.append(log_softmax(t * ridge(x, target, new, penalty), 1))
        middle, seen, floor = x.mean(0), np.unique(y), 1 / (len(y) + 10)
        size = np.sqrt(np.mean((x - middle) ** 2))
        x, new = (x - middle) / size, (new - middle) / size
        model = LogisticRegression(max_iter=500, warm_start=True)
        for c in (1e-4, 1e-3, 1e-2, 1e-1, 1):
            p, share = np.full((len(q), 10), floor), 1 - floor * (10 - len(seen))
            p[:, seen] = share * (model.set_params(C=c).fit(x, y).predict_proba(new) if len(seen) > 1 else 1)
            out.append(np.log(np.clip(p, 1e-12, None)))
    return np.array(out, "f4")


def scores(p, y):
    order = np.argsort(-p, 1, kind="stable")
    first, second = (order[:, k] == y for k in (0, 1))
    return first.mean(), (first | second).mean(), -p[np.arange(len(y)), y].mean()


def balanced(p, y):
    """Mean of the accuracies of the two sides of each question, for the galaxies that reach it."""
    out = []
    for yes, no in zip(page.YES, page.NO):
        use, side = np.isin(y, [*yes, *no]), np.isin(y, yes)
        gap = logsumexp(p[:, list(yes)], 1) - logsumexp(p[:, list(no)], 1)
        hit = np.where(side, gap > 0, gap < 0) + 0.5 * (gap == 0)
        ends = hit[use & side], hit[use & ~side]
        out.append(np.mean([v.mean() for v in ends]) if all(map(len, ends)) else np.nan)
    return out


def draw(predict, y, pool, check, test, largest, seed):
    """Scores and question accuracies of one draw at every N. A probe gives them for each of its settings."""
    order, out = pool[np.random.default_rng(seed).permutation(len(pool))], []
    sizes = [n for n in 2 ** np.arange(2, 14) if n < len(pool)]
    test = order[sizes[-1] :] if test is None else test
    new = np.r_[check, test]
    for n in sizes:
        if n > largest:
            break
        with threadpool_limits(2):
            p = np.reshape(predict(order[:n], new, y[order[:n]]), (-1, len(new), 10))
        chosen, scored = p[:, : len(check)], p[:, len(check) :]
        chosen = [scores(v, y[check]) for v in chosen] if len(check) else []
        out.append((n, chosen, [scores(v, y[test]) for v in scored], [balanced(v, y[test]) for v in scored]))
    return out


def table(predict, y, pool, check, test, draws, largest):
    """Mean, lowest and highest score of the draws for each N."""
    with Pool(4) as workers:
        parts = workers.map(partial(draw, predict, y, pool, check, test, largest), range(draws), 1)
    for each in zip(*parts):
        n, (chosen, scored, asked) = each[0][0], (np.array([v[k] for v in each], float) for k in (1, 2, 3))
        mean = (chosen if chosen.size else scored).mean(0) * (-1, -1, 1)
        best = mean.argmin(0)
        yield n, scored[:, best, range(3)], asked[:, best[0]]


def main(path, *options):
    training, options = "--training" in options, [k for k in options if k != "--training"]
    largest = int(options.pop()) if options[-2:-1] == ["--largest"] else 8192
    options = [k for k in options if k != "--largest"]
    values = options[0] if options else Path(__file__).with_name("classifier.npz")
    parts = [LISTS[k] for k in ("train", "validation", "test")][: 1 if training else 3]
    rows, ends = np.concatenate(parts), np.cumsum([len(v) for v in parts])
    images, y = galaxy10(path, rows)
    network = str(values).endswith(".npy")
    if len(options) > 1:
        predict = version(*options, images)
    else:
        predict = partial(probes, np.load(values)) if network else classifier(page.load(values), images)
    names = SCORES if training else SCORES + QUESTIONS
    print("galaxies,labels," + ",".join(f"{k},{k}_lowest,{k}_highest" for k in names))
    for name, use in (("all", rows >= 0), ("four-band", np.isin(rows, LISTS["four_band"])))[: 1 if training else 2]:
        sets = [v[use[v]] for v in np.split(np.arange(len(rows)), ends[:-1])]
        pool, check, test = (sets[0], [], None) if training else (sets[0], sets[1] if network else [], sets[2])
        for n, a, b in table(predict, y, pool, np.array(check, int), test, 4 if training else 20, largest):
            a = a if training else np.hstack([a, b])
            print(f"{name},{n}," + ",".join(f"{f(v):.5f}" for v in a.T for f in (np.nanmean, np.nanmin, np.nanmax)))


if __name__ == "__main__":
    main(*sys.argv[1:])
