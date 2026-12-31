"""Optional conversion and independent Python benchmark. No role in Rust builds."""

import os, sys, csv, json, time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["VECLIB_MAXIMUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
root = Path(__file__).resolve().parents[1]
source = (
    root.parent if (root.parent / "galaxy10").is_dir() else root.parent / "galaxy10-hl"
)
sys.path.insert(0, str(source))
import numpy as np, h5py, cv2
from galaxy10 import page as p

cv2.setNumThreads(1)
out = root / "target/check"
out.mkdir(exist_ok=True, parents=True)
data = root / "data" if os.environ.get("EXPORT") == "1" else out
model = p.load()
with (data / "vote.bin").open("wb") as f:
    for key, typ in zip(
        "columns mean spread scale examples left right intercept".split(),
        ["<u2", "<f4", "<f4", "<f8", "<f4", "<f8", "<f8", "<f8"],
    ):
        model[key].astype(typ).tofile(f)
with (source / "tables/features.csv").open() as f:
    fs = list(csv.DictReader(f))
assert [int(x["column"]) for x in fs] == model["columns"].tolist()
(data / "features.json").write_text(
    json.dumps([[int(x["column"]), x["family"], x["definition"]] for x in fs])
)
lists = np.load(source / "galaxy10/galaxies.npz")
fit = np.random.default_rng(0).permutation(lists["train"])[:32]
n = int(os.environ.get("QUERIES", 128))
test = np.random.default_rng(42).permutation(lists["test"])[:n]
rows = np.r_[fit, test]
images = np.empty((len(rows), 256, 256, 3), "u1")
with h5py.File(os.environ.get("GALAXY10_H5", source / "Galaxy10_DECals.h5"), "r") as f:
    if os.environ.get("EXPORT") == "1":
        for path in sorted((data / "samples").glob("*.rgb")):
            f["images"][int(path.stem)].tofile(path)
    y = f["ans"][:][rows].astype(int)
    for start in range(0, len(f["images"]), 555):
        idx = np.flatnonzero((rows >= start) & (rows < start + 555))
        if len(idx):
            images[idx] = f["images"][start : start + 555][rows[idx] - start]
np.savez(out / "rows.npz", rows=rows, classes=y)
images.tofile(out / "images.rgb")
print("labels", y[:32], flush=True)


def extract(im):
    raw = np.array([p.features(v, k) for k, v in enumerate(p.views(im))])
    z = p.measure(model, raw)
    return raw, z, p.sums(model, z)


extract(images[0])
timing = []
res = []
for im in images:
    t = time.perf_counter()
    res.append(extract(im))
    timing.append((time.perf_counter() - t) * 1000)
raw, z, v = map(np.stack, zip(*res))
a = z.mean(1).astype("f4")
b = v.mean(1)


def predict():
    return np.exp(p.predict(b, a, np.arange(32), np.arange(32, len(y)), y[:32]))


probs = predict()
ts = []
for _ in range(7):
    t = time.perf_counter()
    predict()
    ts.append(1000 * (time.perf_counter() - t))
np.savez(out / "reference.npz", raw=raw, z=z, v=v, p=probs, times=timing, fit_ms=ts)
with (data / "labels.bin").open("wb") as f:
    for i in range(32):
        np.array([y[i]], "u1").tofile(f)
        a[i].astype("<f4").tofile(f)
        b[i].astype("<f8").tofile(f)
(data / "training-rows.json").write_text(json.dumps(fit.tolist()))
print(
    "image p50 mean p95",
    np.median(timing[32:]),
    np.mean(timing[32:]),
    np.percentile(timing[32:], 95),
    "predict ms/batch",
    np.median(ts),
)
