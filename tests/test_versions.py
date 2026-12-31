"""Compare the code of this repository with stored results of the project.
    python3 -m unittest discover tests
reference.npz holds the features of a drawn galaxy, and 48 galaxies of the training set. The five versions learn the
classes from the first 32 and predict the other 16. The stored predictions are part of the training draws of tables/."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from galaxy10 import classes, page, votes  # noqa: E402
from galaxy10.named import named  # noqa: E402
from galaxy10.ridges import ridges  # noqa: E402
from galaxy10.structure import tables  # noqa: E402

DATA = dict(np.load(ROOT / "tests/reference.npz"))
R, Q, Y = np.arange(32), np.arange(32, 48), DATA["classes"]


def drawing():
    """A barred spiral galaxy on a noisy sky."""
    y, x = np.indices((256, 256)) - 127.5
    r, angle = np.hypot(x, y / 0.7) + 1e-3, np.arctan2(y / 0.7, x)
    light = 160 * np.exp(-r / 22) * (1 + 0.6 * np.cos(2 * (angle - 2.5 * np.log(r)))) + 200 * np.exp(-r / 4)
    light += 90 * np.exp(-((x / 18) ** 2) - (y / 4) ** 2) + 80 * np.exp(-((x - 70) ** 2 + (y + 50) ** 2) / 30)
    noise = np.random.default_rng(0).integers(0, 7, (256, 256, 3))
    return (light[:, :, None] * (1, 0.85, 0.6) + 8 + noise).clip(0, 255).astype("u1")


class Versions(unittest.TestCase):
    def close(self, value, name, limit):
        value = np.asarray(value)
        self.assertEqual(value.shape, DATA[name].shape)
        self.assertLess(abs(value - DATA[name]).max(), limit)

    def probability(self, value, name):
        self.close(np.exp(value).sum(1), "ones", 1e-9)
        self.close(np.exp(value), name, 2e-5)

    def test_features(self):
        """The features of a view that is turned and enlarged."""
        image = page.views(drawing())[2]
        self.close(page.features(image, 2), "page", 1e-4)
        self.close(named(image, 2), "named", 1e-4)
        self.close(ridges(image, 2), "ridges", 1e-4)
        t = tables(image)
        self.close(np.concatenate([v.ravel() for k, v in t.items() if k != "cells"]), "structure", 1e-3)

    def test_first_two(self):
        """The printed classifier, and the version with more example galaxies, from the image to the votes."""
        for file, name in (("classifier", "drawing_votes"), ("classifier_1024", "drawing_votes_1024")):
            model = page.load(ROOT / f"galaxy10/{file}.npz")
            x = [page.features(v, k) for k, v in enumerate(page.views(drawing()))]
            z = [page.measure(model, v[None]) for v in x]
            self.close(np.mean([page.sums(model, v) for v in z], 0)[0], name, 1e-5)
        for votes16, name in (("votes16", "classifier"), ("votes16_1024", "more_examples")):
            self.probability(page.predict(DATA[votes16], DATA["features"], R, Q, Y), name)

    def test_last_three(self):
        """The third layer of the three largest versions, from the predicted votes to the classes."""
        few, many = ({k: DATA[f"{name}_{k}"] for k in votes.CAMPAIGNS} for name in ("fractions", "products"))
        strength, weights, families, panel = (DATA[k] for k in ("strength", "weights", "families", "panel"))
        contrast = votes.contrasts(few, False)
        self.probability(classes.more_features(few, contrast, strength, weights, R, Q, Y), "more_features")
        contrast = votes.contrasts(many, True)
        self.probability(classes.more_targets(many, families, contrast, strength, weights, R, Q, Y), "more_targets")

        def light(fit, new, y):
            return DATA["light"][new]

        result = classes.full_design(many, families, contrast, strength, weights, panel, light, R, Q, Y)
        self.probability(result, "full_design")


if __name__ == "__main__":
    unittest.main()
