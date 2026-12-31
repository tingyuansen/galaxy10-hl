"""The galaxies of the paper in the two public data sets. galaxies.npz lists them by row number.
    images, y = galaxy10("Galaxy10_DECals.h5", LISTS["train"])     images and classes of Galaxy10 DECaLS
    for i, images, votes in gz_evo(folder, LISTS["votes"]): ...    images and vote counts of GZ Evo, in parts
train, validation, test and four_band (the galaxies that AION-1 can read) are rows of Galaxy10 DECaLS. The others are
rows of the 30 training files of GZ Evo, train-00000-of-00030.parquet and so on, in the order of the files.
votes lists every galaxy of the fits, and landmarks the galaxies of structure.dictionary. classifier_fit and
classifier_pool are the arguments train and pool of fit.py."""

from multiprocessing import Pool
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

LISTS = dict(np.load(Path(__file__).with_name("galaxies.npz")))
TAGS = dict(desi=("dr5", "dr8"), dr12=("dr12",), gz2=("gz2",), hubble=("hubble",), candels=("candels",))


def galaxy10(path, rows):
    import h5py

    images, place = np.empty((len(rows), 256, 256, 3), "u1"), np.argsort(rows)
    with h5py.File(path, rdcc_nbytes=2**28) as f:
        for part in np.array_split(place, len(rows) // 128 + 1):
            first = rows[part[0]]
            images[part] = f["images"][first : rows[part[-1]] + 1][rows[part] - first]
        return images, f["ans"][:][rows].astype(int)


def decode(data):
    image = cv.imdecode(np.frombuffer(data, "u1"), cv.IMREAD_COLOR)
    return cv.resize(image, (256, 256), interpolation=cv.INTER_AREA)[:, :, ::-1].copy()


def counts(table):
    """The campaign of each galaxy, with its counts of the answers in the order of votes.CAMPAIGNS."""
    out = {}
    for name, tags in TAGS.items():
        fields = [[k for k in table.column_names if f"-{t}_" in k and not k.endswith(("_fraction", "_total-votes"))]
                  for t in tags]
        v = sum(np.column_stack([table[k].to_numpy() for k in f]).astype(int) for f in fields)
        out |= {i: (name, v[i]) for i in np.flatnonzero(v[:, :3].sum(1)) if i not in out}
    return out


def gz_evo(folder, rows):
    """Parts of the list rows. Each has positions in rows, images, and pairs of a campaign and its vote counts."""
    import pyarrow.parquet as pq

    start, order = 0, np.argsort(rows)
    with Pool() as pool:
        for path in sorted(Path(folder).glob("train-*-of-00030.parquet")):
            file = pq.ParquetFile(path)
            names = [k for k in file.schema_arrow.names if any(f"-{t}_" in k for v in TAGS.values() for t in v)]
            for group in range(file.num_row_groups):
                stop = start + file.metadata.row_group(group).num_rows
                i = order[slice(*np.searchsorted(rows, (start, stop), sorter=order))]
                if len(i):
                    table, at = file.read_row_group(group, columns=["image", *names]), rows[i] - start
                    votes = counts(table.select(names))
                    images = pool.map(decode, [table["image"][int(k)].as_py()["bytes"] for k in at])
                    yield i, np.array(images), [votes[k] for k in at]
                start = stop


def positions(folder, rows):
    import pyarrow.parquet as pq

    files = sorted(Path(folder).glob("train-*-of-00030.parquet"))
    parts = [pq.read_table(f, columns=["ra", "dec"]) for f in files]
    return [np.concatenate([t[k].to_numpy() for t in parts])[rows] for k in ("ra", "dec")]


def fields(ra, dec):
    """One number for each group of galaxies that are linked by separations below one arcminute, for exact.fit."""
    a, b = np.radians(ra), np.radians(dec)
    tree = cKDTree(np.column_stack((np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b))))
    near = tree.sparse_distance_matrix(tree, 2 * np.sin(np.radians(1 / 60) / 2), output_type="coo_matrix")
    return connected_components(near, directed=False)[1]
