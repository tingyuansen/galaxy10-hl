"""Ridge measurements for the largest version of the classifier, for the images and views of page.py. The call
    ridges(views(image)[k], k)
gives 14,688 values, first 7,776 counts of pairs of bright ridges and then 6,912 comparisons of their directions."""

import cv2 as cv
import numpy as np
from numpy import arange, arctan2, clip, cos, exp, hypot, maximum, median, pi, roll, sin, sqrt
from scipy.ndimage import gaussian_filter

from .page import ANGLE, CLOSING, DIST, SKY, STEP, contrast, pack, sample

# There are 48 rings with equal steps in log radius. The offsets around them are 22.5 degrees apart, up to half a turn.
RINGS, OFFSETS, NEAR = exp((arange(48) - 43) * STEP).astype("f")[:, None], arange(-48, 49, 6), slice(4, 13)
TURN, MIRROR = np.expm1(2j * OFFSETS[NEAR] * STEP)[:, None, None, None], -arange(6) % 6


def grids(image, sky):
    # Subtract the sky, smooth the light and find the brightest point near the middle.
    rgb = cv.resize(image, (128, 128), interpolation=cv.INTER_AREA).astype("f")
    light = cv.GaussianBlur((rgb - median(rgb[sky], 0)).mean(2), (7, 7), 1.1)
    noise = 1.4826 * median(abs(light[sky])) + 0.5
    row, col = divmod(((maximum(light, 0) + 0.01) * exp(-DIST / 242)).argmax(), 128)

    # The centre is the point within two pixels about which the light is most symmetric.
    (dy, dx), (v, u) = np.indices((9, 9), "f").reshape(2, 81, 1, 1) / 2 - 2, np.indices((25, 25), "f") - 12
    patch = sample(light, (col + dx + u).reshape(-1, 25), (row + dy + v).reshape(-1, 25))
    z, window = maximum(patch.reshape(81, 25, 25), 0), exp(-(u**2 + v**2) / 90)
    error, norm = (abs(z - z[:, ::-1, ::-1]) * window).sum((1, 2)), (z * window).sum((1, 2))
    best = (error / (norm + 1) + 0.001 * (dx**2 + dy**2).ravel()).argmin()
    x, y = float(col + dx.flat[best]), float(row + dy.flat[best])

    # Two contours of equal light give the radius, the axis ratio and the position angle of the disk.
    size, ratio, axis = [], [], 0
    for f in (0.055, 0.13):
        mask = (light > max(2.5 * noise, f * max(float(light[row, col]), 1))).astype("u1")
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, CLOSING)
        mask[round(y), round(x)] = 1
        labels = cv.connectedComponents(mask)[1]
        m = cv.moments((labels == labels[round(y), round(x)]).astype("u1"), True)
        xx, yy, xy = m["mu20"] / m["m00"] + 1 / 12, m["mu02"] / m["m00"] + 1 / 12, 2 * (m["mu11"] / m["m00"])
        diff = hypot(xx - yy, xy)
        size.append(sqrt(2 * (xx + yy + diff)))
        ratio.append(sqrt(max(2 * (xx + yy - diff), 0)) / size[-1])
        axis += (1 - ratio[-1]) * exp(1j * arctan2(xy, xx - yy))
    r, q = float(clip(size[0], 9, 50)) * RINGS, float(clip((2 * ratio[0] + ratio[1]) / 3, 0.34, 1))
    c, s = cos(np.angle(axis) / 2), sin(np.angle(axis) / 2)

    # Sample the light on circles and then on ellipses of the disk. Add its contrast with the median of each ring.
    for flat in (1, q):
        u, v = r * cos(ANGLE), r * sin(ANGLE) * flat
        z = sample(light, x + c * u - s * v, y + s * u + c * v).astype(float)
        yield z, np.arcsinh(contrast(z, 2 * noise))


def curvature(x, width, step):
    # Second derivatives of the smooth map as a complex number. The phase is twice the angle of a ridge to the radius.
    orders = (2, 0), (0, 2), (1, 1), (1, 0), (0, 1)
    rr, tt, rt, r, t = (gaussian_filter(x, width, k, mode=("reflect", "wrap")) for k in orders)
    return rr - tt - 2 * step * r + 2j * (rt - step * t)


def pairs(a, b, offsets):
    # Mean product of a and b at each offset, for the inner and the outer 20 rings and all pairs of six directions.
    a, b = a.reshape(2, -1, 6).conj().swapaxes(1, 2), b.reshape(2, 20, 96, 6)
    return np.stack([a @ roll(b, -d, 2).reshape(2, -1, 6) for d in offsets]) / 1920


def fold(x):
    # A mirror image reverses offsets and directions. The mean of both cases is the same for either sense of winding.
    return (x + x[::-1][:, :, MIRROR][..., MIRROR])[len(x) // 2 :] / 2


def ridges(image, view=0):
    counts, directions = [], []
    for light, x in grids(image, SKY[view]):
        for width in (1, 3):
            # The strength of a ridge is its contrast times its curvature in the map of log radius and angle.
            # Share it between the two nearest of six directions, which are 30 degrees apart.
            z = width**2 * curvature(x, width, 0)
            near = maximum(1 - abs((3 / pi * np.angle(z)[..., None] - arange(6) + 3) % 6 - 3), 0)
            ridge = (maximum(x, 0) * abs(z))[..., None] * near

            # The curvature of the light itself, in true lengths in the disk, gives the exact direction at each point.
            z = curvature(light, width, STEP)
            unit = np.divide(z, abs(z), out=np.zeros_like(z), where=abs(z) > 1e-12)[..., None]

            for gap in (0, 3, 8):
                # Count the pairs of ridges on rings that are gap steps apart. Keep the square root.
                a, b = slice(40), slice(gap, gap + 40)
                seen = pairs(ridge[a], ridge[b], OFFSETS)
                root = sqrt(fold(seen))
                counts.append(root.swapaxes(0, 1))

                # Two ridges can be parallel in the disk or keep the same angle to the radius. Take the cosine of twice
                # the angle between them in both senses. Divide the mean difference and mean square by the root above.
                one, two = (pairs(ridge[a] * unit[a] ** k, ridge[b] * unit[b] ** k, OFFSETS[NEAR]) for k in (1, 2))
                square = (abs(TURN) ** 2 * seen[NEAR] + (TURN**2 * two).real) / 2
                change = np.stack([fold((TURN * one).real), fold(square)])
                directions.append(change[:, 1:] / maximum(root[1:5], 1e-15))
    return pack(counts, directions)
