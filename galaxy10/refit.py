"""Fit the layers that learn from Galaxy Zoo, from the files of GZ Evo. It reads no class of Galaxy10 DECaLS.
    python3 -m galaxy10.refit FOLDER classifier OUT          the printed classifier
    python3 -m galaxy10.refit FOLDER more_examples OUT       with 1024 example galaxies
    python3 -m galaxy10.refit FOLDER more_features OUT       the larger versions
    python3 -m galaxy10.refit FOLDER more_targets OUT
    python3 -m galaxy10.refit FOLDER full_design OUT
FOLDER holds the 30 training files. The first two commands write classifier.npz to the folder OUT. The others write
bank.npz, model.npz and, for the full design, second.npz, with 25 GB of features that a second command uses again.
evaluate.py reads these files."""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import exact, fit, votes
from .data import LISTS, TAGS, fields, gz_evo, positions
from .larger import stack
from .named import named
from .ridges import ridges
from .structure import dictionary, patches, similarity, tables

BANK = {}


def share(bank):
    threadpool_limits(1)
    BANK.update(bank)


def first(image):
    """The features and the similarities of one image for votes.py."""
    t = {k: v[None] for k, v in tables(image).items()}
    parts = [v[0] for v in patches(t["cells"], BANK).values()]
    return np.concatenate([named(image)[:3888], *parts]), similarity(t, BANK)[0]


def collect(folder, rows, functions, files, setup=None):
    """Apply functions to every image of the list rows. Store each result as one array on disk. Return the votes."""
    out, answers = None, [None] * len(rows)
    with Pool(initializer=share, initargs=(setup or {},)) as pool:
        for i, images, part in gz_evo(folder, rows):
            values = [pool.map(f, images, 4) for f in functions]
            values = list(zip(*values[0])) if len(functions) < len(files) else values
            if out is None:
                sizes = [(len(rows), len(v[0])) for v in values]
                out = [np.lib.format.open_memmap(f, "w+", "f4", k) for f, k in zip(files, sizes)]
            for array, v in zip(out, values):
                array[i] = v
            for j, v in zip(i, part):
                answers[j] = v
    return answers


def small(folder, out, m):
    rows = LISTS["classifier_fit"]
    answers = collect(folder, rows, [named], [out / "named.npy"])
    x, pool = np.load(out / "named.npy", mmap_mode="r"), np.searchsorted(rows, LISTS["classifier_pool"])
    counts = np.array([v for _, v in answers], "f4")
    model = fit.fit(x, counts / counts[:, :3].sum(1, keepdims=True), np.arange(len(rows)), pool, m)
    np.savez(out / "classifier.npz", **model)


def large(folder, out, name):
    rows, landmarks = LISTS["votes"], LISTS["landmarks"]
    if not (out / "answers.npz").exists():
        parts = {}
        with Pool(initializer=share, initargs=({},)) as pool:
            for i, images, _ in gz_evo(folder, landmarks):
                parts |= zip(i, pool.map(tables, images))
        bank = dictionary(stack([parts[k] for k in range(len(landmarks))]))
        np.savez(out / "bank.npz", **bank)
        answers = collect(folder, rows, [first], [out / "raw.npy", out / "similar.npy"], bank)
        kept = {k: np.array([j for j, v in enumerate(answers) if v[0] == k]) for k in TAGS}
        counts = {k: np.array([answers[j][1] for j in v]) for k, v in kept.items()}
        np.savez(out / "answers.npz", **{f"{k}_rows": v for k, v in kept.items()}, **counts)
    answers = np.load(out / "answers.npz")
    raw, similar = (np.load(out / f"{k}.npy", mmap_mode="r") for k in ("raw", "similar"))
    counts = {k: (answers[f"{k}_rows"], answers[k]) for k in TAGS}
    model = votes.fit(raw, similar, counts, np.searchsorted(rows, landmarks), name != "more_features")
    np.savez(out / "model.npz", **model)
    if name == "full_design":
        desi, counts = rows[counts["desi"][0]], counts["desi"][1]
        arms, whole = exact.chosen(counts)
        use = np.union1d(arms, whole)
        collect(folder, desi[use], [named, ridges], [out / "named.npy", out / "pairs.npy"])
        x = [np.load(out / f"{k}.npy", mmap_mode="r") for k in ("named", "pairs")]
        second = exact.fit(*x, counts, fields(*positions(folder, desi)), use)
        np.savez(out / "second.npz", **{f"{a}_{b}": v for a, part in second.items() for b, v in part.items()})


def main(folder, name, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sizes = dict(classifier=256, more_examples=1024)
    small(folder, out, sizes[name]) if name in sizes else large(folder, out, name)


if __name__ == "__main__":
    main(*sys.argv[1:])
