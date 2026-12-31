"""The 256 example galaxies of the second layer, grouped by the class of their votes (fig_examples)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend("agg")
plt.rcParams.update({"font.family": "serif", "font.size": 9})
HERE, COLUMNS, WIDTH, HEAD, PAD = Path(__file__).parent, 20, 7.1, 0.19, 0.010  # inches
CLASSES = ("Disturbed", "Merging", "Round smooth", "In-between smooth", "Cigar-shaped smooth", "Barred spiral",
           "Tight spiral", "Loose spiral", "Edge-on without bulge", "Edge-on with bulge")

data, cell = np.load(HERE / "examples.npz"), WIDTH / COLUMNS
groups = [data["thumbnails"][data["label"] == k] for k in range(10)]
height = sum(HEAD + cell * np.ceil(len(g) / COLUMNS) for g in groups) + 0.02
fig, top = plt.figure(figsize=(WIDTH, height)), height
for name, group in zip(CLASSES, groups):
    top -= HEAD
    fig.text(0.02 / WIDTH, (top + 0.05) / height, f"{name} ({len(group)})", va="bottom")
    for j, image in enumerate(group):
        x, y, side = j % COLUMNS * cell + PAD, top - (j // COLUMNS + 1) * cell + PAD, cell - 2 * PAD
        ax = fig.add_axes([x / WIDTH, y / height, side / WIDTH, side / height])
        ax.imshow(image, interpolation="lanczos")
        ax.axis("off")
    top -= cell * np.ceil(len(group) / COLUMNS)
fig.savefig(HERE / "fig_examples.pdf", dpi=300)
