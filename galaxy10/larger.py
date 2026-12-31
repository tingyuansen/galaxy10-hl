"""The three largest versions of the classifier, from images to classes.
    views3 = measure(images, bank)
    p = more_features(views3, model, r, q, y)
    p = more_targets(views3, model, r, q, y)
    p = full_design(views3, model, second, direct, r, q, y)
bank comes from structure.dictionary, model from votes.fit (products=True for the last two versions), second from
exact.fit and direct from read. r and q are the rows of the labelled and of the new galaxies, and y the classes of r."""

from functools import partial

import numpy as np

from . import classes, exact, light, votes
from .named import named
from .page import views
from .ridges import ridges
from .structure import patches, similarity, tables


def stack(batch):
    return {k: np.stack([t[k] for t in batch]) for k in batch[0]}


def measure(images, bank):
    """The inputs of the second layer in three views. The first set of GPs uses the sky of the original image."""
    out = []
    for k, batch in enumerate(zip(*map(views, images))):
        t, own = stack([tables(v) for v in batch]), np.array([named(v, k) for v in batch])
        first = np.array([named(v) for v in batch]) if k else own
        raw = np.hstack([first[:, :3888], *patches(t["cells"], bank).values()])
        pairs = np.array([ridges(v, k) for v in batch])
        out.append(dict(raw=raw, similar=similarity(t, bank), named=own, pairs=pairs))
    return out


def read(images):
    """The tables of the classifier that reads the image directly."""
    return stack([light.measure(v) for v in images])


def second_layer(views3, model, products):
    """Mean votes of the three views, their contrasts, and the strength of the bar and of the winding."""
    parts = [votes.predict(model, v["raw"], v["similar"]) for v in views3]
    answers = {k: np.mean([a[k] for a, _ in parts], 0) for k in votes.CAMPAIGNS}
    return answers, votes.contrasts(answers, products), np.mean([s for _, s in parts], 0)


def families(views3):
    return np.mean([v["raw"][:, :3376] for v in views3], 0)


def more_features(views3, model, r, q, y):
    return classes.more_features(*second_layer(views3, model, False), model["weights"], r, q, y)


def more_targets(views3, model, r, q, y):
    answers, *rest = second_layer(views3, model, True)
    return classes.more_targets(answers, families(views3), *rest, model["weights"], r, q, y)


def full_design(views3, model, second, direct, r, q, y):
    answers, *rest = second_layer(views3, model, True)
    panel = np.stack([exact.predict(second, v["named"], v["pairs"]) for v in views3], 1)
    return classes.full_design(
        answers, families(views3), *rest, model["weights"], panel, partial(light.predict, direct), r, q, y)
