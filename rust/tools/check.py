"""Check the test queries, separately from the 32 calibration examples."""

import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
check = root / "target/check"
ref = dict(np.load(check / "reference.npz"))
fs = json.loads((root / "data/features.json").read_text())
cols = np.array([x[0] for x in fs])


def read(name):
    times = json.loads((check / (name + ".log")).read_text().splitlines()[-1])
    view = np.dtype([("raw", "<f4", 5496), ("z", "<f8", 256), ("v", "<f8", 16)])
    layout = np.dtype([("views", view, 3), ("p", "<f8", 10)])
    return np.memmap(check / (name + ".bin"), layout, mode="r"), np.array(times)


def report(name):
    data, times = read(name)
    assert len(times) == len(data) == len(ref["raw"])
    query = slice(32, None)
    print(
        name,
        "ms/image p50, p95, mean",
        np.percentile(times[query], [50, 95]),
        times[query].mean(),
    )
    x = data["views"][query]
    p, truth = data["p"][query], ref["p"]
    raw = abs(x["raw"][:, :, cols] - ref["raw"][query][:, :, cols])
    errors = {
        "features": raw,
        "scaled": abs(x["z"] - ref["z"][query]),
        "votes": abs(x["v"].mean(1) - ref["v"][query].mean(1)),
        "classes": abs(p - truth),
    }
    for key, d in errors.items():
        print(
            f"{key:10s} MAE {d.mean():.5g} p99 {np.percentile(d, 99):.5g} "
            f"max {d.max():.5g} >1e-4 {(d > 1e-4).sum()}/{d.size}"
        )
        assert np.isfinite(d).all()
    match = p.argmax(1) == truth.argmax(1)
    print("top-1 match", match.sum(), "/", len(truth))
    for i in np.flatnonzero(raw.max((0, 1)) > 1e-4):
        print("   ", fs[i][0], fs[i][2], f"{raw[:, :, i].max():.4g}")
    # Regression bounds for this particular test set including hard thresholds.
    assert match.all()
    assert np.max(abs(p.sum(1) - 1)) < 1e-10
    assert raw.max() < 0.004 and raw.mean() < 1e-6
    assert errors["scaled"].max() < 0.001
    for d in (errors["votes"], errors["classes"]):
        assert d.max() < 1e-4 and d.mean() < 1e-6


if __name__ == "__main__":
    print("Python ms/image p50 p95", np.percentile(ref["times"][32:], [50, 95]))
    for arg in sys.argv[1:] or ["native"]:
        report(arg)
