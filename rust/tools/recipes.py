"""Extract just the plotting instructions, never the paper galaxy's measurements."""

import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
repo = (
    root.parent if (root.parent / "galaxy10").is_dir() else root.parent / "galaxy10-hl"
)
source = repo / "figures/features.npz"
features = json.loads((root / "data/features.json").read_text())
with np.load(source) as archive:
    recipes = json.loads(str(archive["cells"]))
groups = []
for name, items in recipes.items():
    ids = [
        i
        for i, (_, f, _) in enumerate(features)
        if f == name or (f.startswith("Spiral") and name.startswith("Spiral"))
    ]
    assert len(ids) == len(items)
    groups.append([[i, *args] for i, args in zip(ids, items)])
assert sorted(i for group in groups for i, *_ in group) == list(range(256))
(root / "data/recipes.json").write_text(json.dumps(groups))
