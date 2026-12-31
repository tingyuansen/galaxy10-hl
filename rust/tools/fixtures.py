"""Pack the original independent class test and three views of sample 8732."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[1]
source = (
    root.parent if (root.parent / "galaxy10").is_dir() else root.parent / "galaxy10-hl"
)
sys.path.insert(0, str(source))
from galaxy10 import page
import numpy as np

with (
    np.load(source / "tests/reference.npz") as ref,
    (root / "tests/classes.bin").open("wb") as f,
):
    ref["classes"].astype("u1").tofile(f)
    ref["features"].astype("<f4").tofile(f)
    ref["votes16"].astype("<f8").tofile(f)
    ref["classifier"].astype("<f8").tofile(f)
rgb = np.fromfile(root / "data/samples/8732.rgb", "u1").reshape(256, 256, 3)
model = page.load()
x = np.array([page.features(v, i) for i, v in enumerate(page.views(rgb))])
z = page.measure(model, x)
with (root / "tests/image.bin").open("wb") as f:
    x[:, model["columns"]].astype("<f4").tofile(f)
    page.sums(model, z).astype("<f8").tofile(f)
