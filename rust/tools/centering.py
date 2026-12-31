"""Illustrative translations of just the six built-in images. No archive access."""

from pathlib import Path
import json
import subprocess
import numpy as np

root = Path(__file__).resolve().parents[1]
exe = root / "target/release/galaxy-hl"
offsets = [0, 2, 4, 8, 16, 32, 48]
results = {j: [] for j in offsets}
for path in sorted((root / "data/samples").glob("*.rgb")):
    image = np.fromfile(path, "u1").reshape(256, 256, 3)
    bg = np.median(image[[0, -1]], axis=(0, 1)).astype("u1")
    trials = [
        (d, a * d, b * d)
        for d in offsets
        for a, b in [(1, 0), (-1, 0), (0, 1), (0, -1)]
    ]
    inputs = bytearray()
    for d, dx, dy in trials:
        moved = np.roll(image, (dy, dx), axis=(0, 1))
        if dx > 0:
            moved[:, :dx] = bg
        if dx < 0:
            moved[:, dx:] = bg
        if dy > 0:
            moved[:dy, :] = bg
        if dy < 0:
            moved[dy:, :] = bg
        inputs.extend(moved.tobytes())
    run = subprocess.run(
        [exe, "--features"], input=inputs, capture_output=True, check=True
    )
    rows = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(rows) == len(trials)
    base = rows[0]
    for (d, dx, dy), row in zip(trials, rows):
        c = np.array(row["geometry"][0][:2])
        c0 = np.array(base["geometry"][0][:2])
        err = np.linalg.norm(2 * (c - c0) - [dx, dy])
        z = np.array(row["features"])
        assert len(z) == 256 and np.all(np.isfinite(z))
        same = np.argmax(row["classes"]) == np.argmax(base["classes"])
        results[d].append((err, same, np.linalg.norm(z - base["features"])))
print(
    "shift | center error median / max (input px) | within 2 px | unchanged class | median L2 drift"
)
for d, v in results.items():
    err, same, drift = np.array(v).T
    print(
        f"{d:5} | {np.median(err):.2f} / {err.max():.2f} | {(err <= 2).sum()}/{len(v)} | {same.sum():.0f}/{len(v)} | {np.median(drift):.5f}"
    )
