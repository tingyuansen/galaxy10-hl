"""Further measurements of a galaxy image (256 x 256 RGB, uint8) for the larger versions of the classifier.
    t = tables(image)                     twelve structure tables, and the cells of 720 small patches
    bank = dictionary(landmark_tables)    the reference values of the landmark galaxies
    k = similarity(batch, bank)           the likeness of each galaxy of a batch to each landmark
    p = patches(batch["cells"], bank)     the types of the patches of each galaxy and where they lie
A batch is a dict with the stacked tables of several galaxies. A view of page.py is measured like an image."""

import cv2 as cv
import numpy as np
from numpy import arange, arctan2, clip, cos, diff, exp, hypot, log, maximum, median, minimum, pi, roll, sin, sqrt
from scipy.special import softmax

from .page import ANGLE, CLOSING, DIST, SKY, X, Y, pack, sample

FIELDS = "core outline nuclei disk pitch arms tails excess deprojected circular coherence flow".split()
RIM = SKY[0]


def smooth(image, width, **more):
    return cv.GaussianBlur(image, (0, 0), width, **more)


def frame(image):
    """The colours and light on 128 x 128 pixels less the sky. Then the noise, the peak, its pixel and the centre."""
    rgb = cv.resize(image, (128, 128), interpolation=cv.INTER_AREA).astype("f")
    rgb -= median(rgb[RIM], 0)
    light = cv.GaussianBlur(rgb.mean(2), (7, 7), 1.1)
    row, col = divmod(((maximum(light, 0) + 0.01) * exp(-DIST / 242)).argmax(), 128)
    # The centre is the point about which the light changes least under a half turn.
    (dy, dx), (v, u) = np.indices((9, 9), "f").reshape(2, 81, 1, 1) / 2 - 2, np.indices((25, 25), "f") - 12
    z = maximum(sample(light, (col + dx + u).reshape(-1, 25), (row + dy + v).reshape(-1, 25)).reshape(81, 25, 25), 0)
    window = exp(-(u**2 + v**2) / 90)
    error, norm = (abs(z - z[:, ::-1, ::-1]) * window).sum((1, 2)), (z * window).sum((1, 2))
    best = (error / (norm + 1) + 0.001 * (dx**2 + dy**2).ravel()).argmin()
    noise, peak = 1.4826 * median(abs(light[RIM])) + 0.5, max(float(light[row, col]), 1)
    return rgb, light, noise, peak, row, col, float(col + dx.flat[best]), float(row + dy.flat[best])


def region(image, level, x, y):
    """The connected region above a level that holds the centre, with small gaps closed."""
    mask = cv.morphologyEx((image > level).astype("u1"), cv.MORPH_CLOSE, CLOSING)
    mask[round(y), round(x)] = 1
    labels = cv.connectedComponents(mask)[1]
    return labels == labels[round(y), round(x)]


def ellipse(mask):
    """Centre, half axes and direction of the ellipse with the second moments of a region."""
    m = cv.moments(mask.astype("u1"), True)
    x, y, xx, yy, xy = (m[k] / m["m00"] for k in ("m10", "m01", "mu20", "mu02", "mu11"))
    xx, yy = xx + 1 / 12, yy + 1 / 12
    gap = hypot(xx - yy, 2 * xy)
    return x, y, sqrt(2 * (xx + yy + gap)), sqrt(2 * (xx + yy - gap)), arctan2(2 * xy, xx - yy) / 2


def half_turn(image, x, y):
    return cv.remap(image, 2 * x - X, 2 * y - Y, cv.INTER_NEAREST)


# The region that holds the core, at ten levels of brightness. The rows are the centre, the half axes, their ratio,
# the direction, the area, how well the region fills its ellipse and its hull, the length of its edge and its light.
def contours(light, noise, peak, row, col):
    floor, parts, rows = min(0.4 * peak, 1.8 * noise), [], []
    for level in (0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.65, 0.8, 0.9):
        mask = (light > floor + (peak - floor) * level).astype("u1")
        mask[row, col] = 1
        _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
        left, top, w, h, area = stats[labels[row, col]]
        parts.append(labels == labels[row, col])
        box, inside = parts[-1][top : top + h, left : left + w].astype("u1"), light[parts[-1]]
        x, y, a, b, angle = ellipse(box)
        edge = cv.findContours(box, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0][0]
        hull, around = cv.convexHull(edge), cv.arcLength(edge, True) / (pi * (a + b))
        full = cv.contourArea(hull) + 0.5 * cv.arcLength(hull, True) + 1
        shape = x + left, y + top, a, b, b / a, angle, area, area / (pi * a * b), area / full, around
        rows.append([*shape, inside.mean() / peak, inside.sum()])
    return np.array(rows).T, parts[0]


# nuclei. The three strongest other peaks at two blur widths, with their brightness, distance, colour and the
# faintest light on the way to the centre. The last two values tell how concentrated the light of the galaxy is.
def nuclei(rgb, light, noise, peak, inside, cx, cy, size):
    r, flux, out = hypot(X - cx, Y - cy), maximum(light - noise, 0), []
    for width in (1.0, 2.5):
        s, best = smooth(flux, width), np.zeros((3, 7))
        tops = (s == cv.dilate(s, np.ones((5, 5), "u1"))) & (s > max(3 * noise, 0.08 * peak))
        ys, xs = np.nonzero(tops & (r > max(3.0, size * 0.18)) & (r < max(20.0, size * 2.2)))
        score = s[ys, xs] / (1 + (r[ys, xs] / max(size, 6.0)) ** 2)
        for slot, k in zip(best, np.argsort(-score)):
            at = ys[k], xs[k]
            low = sample(s, np.linspace(cx, xs[k], 32)[None], np.linspace(cy, ys[k], 32)[None]).min()
            slot[:3], slot[3:5] = (s[at] / peak, score[k] / peak, r[at] / size), (s[at] / (low + noise), low / peak)
            slot[5:] = inside[at], float(np.ptp(rgb[at])) / (s[at] + noise)
        out += [len(xs), inside[ys, xs].sum(), score.sum() / peak, *best.ravel()]
    order, moment = np.sort(flux[inside]), flux * r * r * inside
    n, cut = len(order), order[np.searchsorted(order.cumsum()[:-1], 0.8 * order.sum())]
    gini = ((2 * arange(n) + 1 - n) * order).sum() / (n * (order.sum() + 1))
    return pack(out, gini, moment[flux >= cut].sum() / (moment.sum() + 1))


RAYS, RINGS = arange(128, dtype="f") * (pi / 64), np.geomspace(0.10, 1.7, 48).astype("f")[:, None]


# disk. Profiles over 48 rings of the light, the colour, the scatter, the asymmetry and the harmonics around a ring.
# pitch. How the phases of the first five harmonics turn with radius. A bar keeps its phase and an arm does not.
def disk(rgb, light, noise, peak, cx, cy, size, q, angle):
    a, u, v, co, si = clip(size, 5, 54), RINGS * cos(RAYS), RINGS * sin(RAYS) * max(q, 0.2), cos(angle), sin(angle)
    u, v = cx + a * (u * co - v * si), cy + a * (u * si + v * co)
    z, color, out = sample(light, u, v), median(sample(rgb, u, v), 1), []
    med = median(z, 1, keepdims=True)
    base = maximum(med, 0) + 2 * noise
    d = clip((z - med) / base, -1.5, 1.5)
    turned, red = roll(d, 64, 1), (color[:, 0] - color[:, 2]) / base.ravel()
    odd, even, fine = abs(d - turned), (d + turned) / 2, abs(d - 0.5 * (roll(d, 4, 1) + roll(d, -4, 1)))
    modes = np.fft.rfft(d) / 128
    amp = abs(modes[:, 1:9])
    curves = med / peak, color / peak, red, d.std(1), odd.mean(1), fine.mean(1), even.std(1), amp[:, :4]
    for lo, hi in ((3, 24), (14, 34), (22, 43), (10, 43)):
        m = modes[lo:hi, 1:6]
        level, fixed = abs(m).mean(0), abs(m.mean(0))
        out += [fixed, level, fixed / (level + 0.02)]
        for lag in (2, 5):
            product = m[lag:] * m[:-lag].conj()
            mean, scale = product.mean(0), abs(product).mean(0) + 0.0004
            out += [mean.real / scale, abs(mean.imag) / scale, abs(mean) / scale]
        power = abs(np.fft.fft(m * np.hanning(len(m))[:, None], 96, 0)) / len(m)
        left, right = power[1:25], power[-1:-25:-1]
        out += [maximum(left, right)[::3], abs(left - right).max(0)]
    middle = odd[10:36], fine[15:38], amp[8:28, 1], amp[22:38, 1]
    focus = median(middle[0]), *(m.mean() for m in middle), np.abs(modes[8:28, 2].mean())
    focus += amp[18:39, 2:].mean(), red[5:16].mean(), red[22:35].mean(), (even[18:38] ** 2).mean()
    return pack(focus), pack(*curves, np.linalg.norm(amp[:, 4:], axis=1)), pack(*out), arms(d)


# arms. The local direction of ridges in log radius and angle, for three widths and five ranges of radius. Each has
# the strength, the balance of the two senses of winding, and a histogram of the directions folded over the senses.
def arms(d):
    out, step = [], log(RINGS[1, 0] / RINGS[0, 0]) / RAYS[1]
    for s in (0.8, 1.6, 3.2):
        w = smooth(np.pad(d, ((0, 0), (20, 20)), mode="wrap"), s, sigmaY=s / step)
        da, dr = cv.Sobel(w, -1, 1, 0, scale=s / 8), cv.Sobel(w, -1, 0, 1, scale=s / (8 * step))
        tensor = np.dstack((dr * dr + da * da, dr * dr - da * da, 2 * dr * da))
        tensor = smooth(tensor, s * 1.5, sigmaY=s * 1.5 / step)[:, 20:-20].transpose(2, 0, 1)
        for lo, hi in ((4, 18), (14, 26), (22, 34), (30, 42), (12, 42)):
            p, a, t = tensor[:, lo:hi]
            size, net, both = hypot(a, t), abs(t.sum()), abs(t).sum()
            weight, total = size / (p + 0.0004), size.sum() + 0.0001
            out += [p.mean(), sqrt(p).mean(), weight.mean(), weight.std(), a.sum() / total, net / total, both / total]
            out += [net / (both + 0.0001), abs(t.mean(1)).mean() / (abs(t).mean() + 0.0001)]
            out += [abs(p[:, :64] - p[:, 64:]).mean() / (p.mean() + 0.0004)]
            bins = np.floor(arctan2(t, a) * (12 / pi)).astype(int) % 24
            hist = np.bincount(bins.ravel(), weight.ravel(), 24)
            left, right = hist[:12], hist[:11:-1]
            out += [*((left + right) / t.size), *(abs(left - right) / t.size)]
    return pack(out)


# tails. The region of the galaxy at two blur widths and four levels, with the parts that have no partner after a
# half turn, their light, and the reach of the region along 96 rays. One of these regions gives the ellipse used below.
def tails(light, noise, peak, x, y):
    out, r2, steps = [], (X - x) ** 2 + (Y - y) ** 2, arange(64, dtype="f")[:, None]
    for width in (1.0, 2.5):
        s = smooth(light, width)
        sky, turned = 1.4826 * median(abs(s[RIM])) + 0.25, half_turn(s, x, y)
        for share in (0.0, 0.035, 0.12, 0.3):
            mask = region(s, max(2.5 * sky, 1.25 * noise, share * peak), x, y)
            cx, cy, radius, b, angle = ellipse(mask)
            if (width, share) == (1.0, 0.035):
                shape = x, y, clip(radius, 9, 50), clip(b / radius, 0.28, 1), angle
            alone = mask & (half_turn(mask.astype("u1"), x, y) == 0)
            parts = np.sort(np.r_[0, 0, cv.connectedComponentsWithStats(alone.astype("u1"))[2][1:, 4]])
            area, lit, extra = mask.sum(), maximum(s, 0) * mask, maximum(s - turned - 1.5 * sky, 0) * mask
            rays = cv.remap(mask.astype("u1"), cos(ANGLE) * steps + x, sin(ANGLE) * steps + y, cv.INTER_NEAREST)
            reach, mass = (rays * arange(64)[:, None]).max(0) / max(radius, 1), lit.sum() + 1
            odd = reach - roll(reach, 48)
            wide = (roll(odd, 2) + roll(odd, -2) + odd) / 3
            out += [np.log1p(area), b / radius, hypot(cx - x, cy - y) / radius, alone.sum() / area, parts[-1] / area]
            out += [parts[-2] / area, parts[-1] / (alone.sum() + 1), (parts >= 8).sum(), lit[alone].sum() / mass]
            out += [extra.sum() / mass, (extra * r2).sum() / ((lit * r2).sum() + 1), (mask & RIM).sum() / area]
            out += [abs(odd).mean(), odd.std(), wide.max(), wide.std(), abs(reach - roll(reach, 3)).mean()]
            out += [reach.max(), *(abs(np.fft.rfft(reach)) / 96)[1:7]]
    return pack(out), shape


# excess. Light with no partner after a half turn, at three blur widths in five ranges of radius. Each has its share,
# offset, clumping and colour, and the change of the colour under the half turn.
def excess(rgb, light, noise, peak, x, y, a, q, angle):
    dx, dy, co, si, out = X - x, Y - y, cos(angle), sin(angle), []
    major, minor, r, red = dx * co + dy * si, dy * co - dx * si, hypot(dx, dy), smooth(rgb[..., 0] - rgb[..., 2], 1.5)
    rho, change = hypot(major, minor / q) / a, abs(red - half_turn(red, x, y))
    for s in (light, smooth(light, 2.0), smooth(light, 4.0)):
        floor = max(1.4826 * median(abs(s[RIM])), 0.25)
        lit, bright = maximum(s - floor, 0), (s > 2.5 * floor) & (r < 56)
        d, total = maximum(lit - maximum(half_turn(s, x, y) - floor, 0) - 2 * floor, 0), (lit * bright).sum() + 1
        for lo, hi in ((0, 0.35), (0.35, 0.7), (0.7, 1.15), (1.15, 2.2), (0.5, 2.2)):
            v, z, c = (f * (bright & (rho >= lo) & (rho < hi)) for f in (d, lit, change))
            m, w = z.sum() + 1, v.sum() + 1
            out += [(m - 1) / total, (w - 1) / total, v.sum() / m, hypot((dx * v).sum(), (dy * v).sum()) / (w * a)]
            out += [(v * r).sum() / ((z * r).sum() + 1), (v * v).sum() / (w * peak), c.sum() / m]
            out += [(red * v).sum() / ((lit * v).sum() + noise), abs((minor * v).sum()) / (a * q * w)]
            out += [abs((major * v).sum()) / (a * w)]
    return pack(out)


# On rings with equal steps of log radius an arm of constant pitch is a straight line. PATHS holds the angles of such
# lines for 17 speeds. The first speed is 0 and the others are eight pitches in both senses.
TRACK, PITCH = np.geomspace(0.10, 1.60, 60).astype("f")[:, None], np.array([60, 45, 32, 24, 18, 14, 11, 8], "f")
SPEED = np.r_[0.0, 1 / np.tan(np.deg2rad(PITCH)), -1 / np.tan(np.deg2rad(PITCH))].astype("f")
PATHS = (arange(96, dtype="f") + SPEED[:, None, None] * log(TRACK) / ANGLE[1]).reshape(-1, 96)
ROWS, WINDOWS = np.tile(arange(60, dtype="f")[:, None], (17, 96)), arange(0, 49, 6)[:, None] + arange(12)


def fold(x):
    """The value without winding, then the larger of the two senses and their difference."""
    a, b = np.split(x[1:], 2)
    return pack(x[0], maximum(a, b), abs(a - b))


# deprojected and circular. Ridges of light added along these lines in nine ranges of radius, with their strength,
# their two-fold symmetry and their persistence. The first grid follows the ellipse and the second is round.
# coherence. The same in four wider ranges, with the best pitch and the balance of the two senses.
def spirals(light, noise, x, y, a, q, angle):
    u, v, co, si, out = a * TRACK * cos(ANGLE), a * TRACK * sin(ANGLE) * q, cos(angle), sin(angle), []
    z = sample(light, x + co * u - si * v, y + si * u + co * v)
    med = median(z, 1, keepdims=True)
    d = clip((z - med) / (maximum(med, 0) + 2 * noise), -1, 1)
    ridge = d - 0.25 * sum(roll(d, k, 1) for k in (-9, -5, 5, 9))
    sums = sample(ridge, PATHS, ROWS, cv.BORDER_WRAP).reshape(17, 60, 96)[:, WINDOWS].mean(2)
    a, b, energy = sums[..., :48], sums[..., 48:], (sums**2).mean(2)
    pair, single = ((0.5 * (a + b)) ** 2).mean(2), ((a - b) ** 2).mean(2)
    links = (sums[:, :-2] * sums[:, 2:]).mean(2) / (sqrt(energy[:, 2:] * energy[:, :-2]) + 0.0002)
    for s in (slice(0, 4), slice(3, 7), slice(5, 9), slice(1, 9)):
        c, p = energy[:, s].mean(1), pair[:, s].mean(1)
        mean, two, best = c.mean() + 0.0001, c[1:].reshape(2, 8), 1 + c[1:].argmax()
        extra, steady = maximum(two - c.mean(), 0), (energy[best, s] + 0.0001) / (energy[:, s].max(0) + 0.0001)
        total = extra.sum() + 0.0001
        out += [fold(c / mean), fold(p / (c + 0.0001)), c[0] / mean, two.max() / mean, np.ptp(two, 0).mean() / mean]
        out += [np.ptp(extra.sum(1)) / total, (extra * PITCH).sum() / total, abs(SPEED[best])]
        out += [p[best] / (c[best] + 0.0001), steady.mean()]
    return pack(*map(fold, (sqrt(energy), sums.max(2), sqrt(pair), sqrt(single), links))), pack(*out)


FAR = ((np.indices((256, 256), "f") - 127.5) ** 2).sum(0) > 110**2
FLOW_Y, FLOW_X = (np.indices((160, 160), "f") - 79.5) / 54
FLOW_A, FLOW_R = arange(48, dtype="f") * (pi / 24), np.geomspace(0.09, 1.32, 18).astype("f")[:, None]
FLOW_U, FLOW_V = 79.5 + 54 * FLOW_R * cos(FLOW_A), 79.5 + 54 * FLOW_R * sin(FLOW_A)


def read(z, u=FLOW_U, v=FLOW_V):
    return sample(z, u, v, cv.BORDER_REFLECT_101)


# flow. Bright ridges at three widths, followed two steps along their own direction from 18 rings of 48 points. Each
# has its strength, its angle to the ring, its colour and whether it goes on. The table sums this up in six zones.
def flow(image, light, noise, peak, x, y):
    _, _, radius, b, angle = ellipse(region(light, max(2.5 * noise, 0.06 * peak), x, y))
    a, v, co, si = clip(2 * radius, 16, 103), FLOW_Y * float(clip(b / radius, 0.31, 1)), cos(angle), sin(angle)
    rgb = (image - median(image[FAR][::5], 0)).astype("f")
    rgb = read(rgb, 2 * x + 0.5 + a * (FLOW_X * co - v * si), 2 * y + 0.5 + a * (FLOW_X * si + v * co))
    gray, color, out = rgb.mean(2), rgb[..., 2] - rgb[..., 0], []
    floor = 5 + 2 * median(abs(gray[::4, ::4][(FLOW_X**2 + FLOW_Y**2)[::4, ::4] > 1.3]))
    for width in (1.0, 2.4, 5.5):
        g = smooth(gray, width)
        xx, xy, yy = (cv.Sobel(g, -1, 2 - i, i, ksize=3, scale=width**2 / 4) for i in range(3))
        gap, normal, base = hypot(yy - xx, 2 * xy), 0.5 * arctan2(-2 * xy, yy - xx), maximum(g, 0) + floor
        curve = 0.5 * (gap - xx - yy)
        ridge = minimum(maximum(curve, 0), gap) / base
        sine, cosine = ridge * sin(2 * normal), ridge * cos(2 * normal)
        axis = 0.5 * arctan2(read(sine), read(cosine))

        def follow(way):
            u, v = FLOW_U - way * sin(axis), FLOW_V + way * cos(axis)
            to = 0.5 * arctan2(read(sine, u, v), read(cosine, u, v))
            dot, mid = cos(to - axis), read(ridge, u, v)
            way = np.where(dot >= 0, 1, -1).astype("f") * way
            end = read(ridge, u - way * sin(to), v + way * cos(to))
            return np.stack((mid, end, minimum(mid, end) * dot**2), 2)

        ends, z, b, u = (follow(-2 * width), follow(2 * width)), read(g), read(base), read(ridge)
        short, long, med = minimum(*ends), maximum(*ends), median(z, 1, keepdims=True)
        lean, keep, blue = 2 * (axis - FLOW_A), minimum(short[..., 2], u), read(smooth(color, width)) / b
        both, turn = minimum(u, roll(u, 24, 1)), sin(lean) * keep
        panel = [np.arcsinh(z / floor), (z - med) / (maximum(med, 0) + floor), blue, u, read(curve) / b, read(gap) / b]
        panel += [u * cos(lean), abs(u * sin(lean)), both, u - both, keep, keep * cos(lean), abs(turn), keep * blue]
        panel = np.dstack((*panel, minimum(u, long[..., 2]) - keep, short, long))
        zones, other, spin = panel.reshape(6, 144, 21), abs(panel - roll(panel, 24, 1)), turn.mean(1)
        out += [zones.mean(1), zones.std(1), np.partition(zones, -8, 1)[:, -8:].mean(1)]
        out += [other.reshape(6, 3, 48, 21).mean((1, 2)), abs(spin), abs(spin.reshape(6, 3).mean(1))]
        out += [spin[:-3] * spin[3:], (turn * roll(turn, 24, 1)).mean(1)]
    return pack(*out)


CELL_R, CELL_A = np.geomspace(6, 82, 10).astype("f").repeat(24)[:, None, None], np.tile(FLOW_A[::2], 10)[:, None, None]
CELL_V, CELL_U = np.indices((4, 4), "f") - 1.5


# cells. Patches of 4 x 4 points at three widths on ten rings with 24 angles, turned outwards and mirrored so that the
# brighter side is last. They hold three maps of the slope of the light, the light, the colour and ten summary values.
def cells(image, x, y):
    rgb, co, si, out = image.astype("f"), cos(CELL_A), sin(CELL_A), []
    gray, red = rgb.mean(2), rgb[..., 0] - rgb[..., 2]
    for width in (2.0, 5.0, 10.0):
        u, v = CELL_R + width * CELL_U, width * CELL_V
        at = [p.reshape(-1, 4) for p in (2 * x + 0.5 + u * co - v * si, 2 * y + 0.5 + u * si + v * co)]
        g = smooth(gray, width * 0.45)
        slopes = (cv.Sobel(g, -1, i, 1 - i, scale=width / 8) for i in (1, 0))
        light, color, dx, dy = (read(z, *at).reshape(-1, 4, 4) for z in (g, smooth(red, width * 0.45), *slopes))
        light, rise, arc = light - median(gray[::2, ::2][RIM]), dx * co + dy * si, dy * co - dx * si
        power = hypot(rise, arc)

        def avg(z):
            return z.mean((1, 2), keepdims=True)

        norm, base, flip = sqrt(avg(power**2) + 4), maximum(avg(light), 0) + 10, avg(light * CELL_V) < 0
        lift, tint = light - avg(light), color - avg(color)
        maps = rise / norm, np.where(flip, -arc, arc) / norm, power / norm, lift / (3 * norm), tint / (norm + 4)
        maps = np.stack([np.where(flip, m[:, ::-1], m) for m in maps], 3).reshape(240, 80)
        rest = log(CELL_R), np.full_like(CELL_R, log(width)), np.arcsinh(avg(light) / 5), avg(color) / base, log(norm)
        rest += norm / base, abs(avg(arc)) / norm, avg(rise) / norm, avg(abs(tint)) / base, avg(power) / norm
        out.append(np.hstack((maps, *(v[:, 0] for v in rest))))
    return np.vstack(out).astype("f2")


# core. A summary of the tables outline, nuclei and disk in 33 values.
# outline. The rows of contours, relative to the lowest level, and their changes from one level to the next.
def tables(image):
    rgb, light, noise, peak, row, col, x, y = frame(image)
    levels, inside = contours(light, noise, peak, row, col)
    u, v, a, b, q, angle, area, fill, solid, edge, mean, flux = levels
    size, cx, cy, axis = max(a[0], 1.0), u[-2:].mean(), v[-2:].mean(), (1 - q) / (1 + q) * exp(2j * angle)
    offset, drift = hypot(u - cx, v - cy), hypot(diff(u), diff(v)) / a[:-1]
    outline = np.log1p(area), q, fill, solid, edge, mean, offset / a, offset / size, a / size, b / b[0], area / area[0]
    outline += flux / max(flux[0], 1), abs(axis - axis[0]), abs(diff(axis)), diff(q), drift
    peaks = nuclei(rgb, light, noise, peak, inside, cx, cy, size)
    focus, curves, winding, ridges = disk(rgb, light, noise, peak, cx, cy, size, q[0], angle[0])
    core = q[[0, 2, 5, 8]], np.ptp(q), a[[0, 5]], b[[0, 5]], a[6] / a[0], b[6] / b[0], np.log1p(peak / noise)
    core += mean[[0, 4]], fill.min(), solid.min(), edge.max(), hypot(u[0] - u[-1], v[0] - v[-1]) / a[0]
    regions, shape = tails(light, noise, peak, x, y)
    grids = [spirals(light, noise, *shape[:3], ratio, shape[4]) for ratio in (shape[3], 1.0)]
    out = pack(*core, peaks[[4, 6, 9, -2, -1]], focus), pack(*outline), peaks, curves, winding, ridges, regions
    out += excess(rgb, light, noise, peak, *shape), grids[0][0], grids[1][0], pack(grids[0][1], grids[1][1])
    return dict(zip(FIELDS, (*out, flow(image, light, noise, peak, x, y))), cells=cells(image, x, y))


def standard(x, mean, scale):
    return clip((x - mean) / scale, -4, 4).astype("f")


def unit(rows):
    return rows / maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-8)


def project(rows, bank):
    """Keep the 32 strongest components of the maps of a patch and its ten other values."""
    return np.hstack(((rows[:, :80] - bank["center"]) @ bank["axes"].T, rows[:, 80:]))


def posterior(z, mu, var, prior):
    """Probability that a patch belongs to each of the 32 types. A type is a Gaussian without covariances."""
    bias = log(prior) - 0.5 * (log(var) + mu * mu / var).sum(1)
    return softmax((np.hstack((z, z * z)) @ np.hstack((mu / var, -0.5 / var)).T + bias) / 1.6, 1)


# local is the Fisher vector of the patches. It has the share, the mean and the spread of the patches of each type.
# The others follow the types and 16 values of the patch around each ring. profiles has their means, bands has the
# strength of their harmonics, and alignment tells how the phase of harmonics 1 to 3 turns from ring to ring.
def patches(cells, bank):
    (mean, scale, mu, var, prior), parts = (bank[f"mix{i}"] for i in range(5)), []
    for block in np.split(cells, range(64, len(cells), 64)):
        n, z = len(block), standard(project(block.reshape(-1, 90).astype("f"), bank), mean, scale)
        p, rows = posterior(z, mu, var, prior), np.hstack((z, z * z)).reshape(n, 720, -1)
        types, share = p.reshape(n, 720, 32).swapaxes(1, 2), prior[:, None]
        mass, (first, second) = types.sum(2, keepdims=True), np.split(types @ rows, 2, 2)
        spread = (second - 2 * mu * first + (mu * mu - var) * mass) / (var * sqrt(2))
        fisher = np.concatenate((mass - 720 * share, (first - mu * mass) / sqrt(var), spread), 2) / sqrt(share)
        fisher = np.sign(fisher) * sqrt(abs(fisher))
        fisher /= sqrt(maximum(np.linalg.norm(fisher, axis=2, keepdims=True), 1e-6))

        f = np.fft.rfft(np.hstack((sqrt(p), z[:, :8], z[:, -8:])).reshape(n, 3, 10, 24, 48), axis=3) / 24
        power, cross, align = abs(f) ** 2, f[:, :, 1:, 1:4] * f[:, :, :-1, 1:4].conj(), []
        strength = [sqrt(power[:, :, :, lo:hi].sum(3).mean(1)) for lo, hi in ((1, 2), (2, 3), (3, 6), (6, 13))]
        for c in (cross[:, :, :5], cross[:, :, 4:]):
            align += [c.real.mean((1, 2)), abs(c.imag.mean((1, 2))), abs(c.imag).mean((1, 2))]
        arrays = unit(fisher.reshape(n, -1).astype("f")), f[:, :, :, 0].real, np.stack(strength, 1), np.stack(align, 1)
        parts.append([v.reshape(n, -1) for v in arrays])
    return dict(zip(("local", "profiles", "bands", "alignment"), map(np.concatenate, zip(*parts))))


def dictionary(tables):
    """Standardize the tables of the landmarks. Fit the components and the 32 types to 64 patches of each of 512."""
    bank, rng, some = {}, np.random.default_rng(1701), tables["cells"][:512]
    for name in FIELDS:
        mean, scale = (f(tables[name], 0, "d").astype("f") for f in (np.mean, np.std))
        bank |= {name + "_mu": mean, name + "_scale": maximum(scale, 1e-5)}
        bank[name] = standard(tables[name], mean, bank[name + "_scale"])
    n = len(some)
    rows = some[rng.choice(n, n, replace=False)[:, None], rng.integers(720, size=(n, 64))].reshape(-1, 90).astype("f")
    bank["center"] = rows[:, :80].mean(0)
    x = rows[:, :80] - bank["center"]
    bank["axes"] = np.linalg.eigh(x.T @ x / len(x))[1][:, -32:].T.copy()

    x = project(rows, bank)
    mean, scale = x.mean(0), maximum(x.std(0), 1e-5)
    x = standard(x, mean, scale)
    mu, var, prior = x[rng.choice(len(x), 32, replace=False)], 1, 1 / 32
    for step in range(12):  # Six steps give a patch to the nearest type. Six more share it among the types.
        nearest = (x @ mu.T - 0.5 * (mu * mu).sum(1)).argmax(1)
        p = np.eye(32, dtype="f")[nearest] if step < 6 else posterior(x, mu, var, prior)
        mass = p.sum(0)[:, None] + 1e-5
        mu = p.T @ x / mass
        var, prior = maximum(p.T @ (x * x) / mass - mu * mu, 0.14), mass[:, 0] / mass.sum()
    bank |= {f"mix{i}": v for i, v in enumerate((mean, scale, mu, var, prior))}
    local = patches(tables["cells"], bank)["local"]
    bank["offset"] = local.mean(0)
    return bank | {"local": unit(local - bank["offset"])}


def similarity(tables, bank):
    """Four tenths compare the patches and six tenths the twelve tables. A galaxy equal to a landmark gives 1."""
    out = unit(patches(tables["cells"], bank)["local"] - bank["offset"]) @ bank["local"].T * 0.4
    for name in FIELDS:
        x, base = standard(tables[name], bank[name + "_mu"], bank[name + "_scale"]), bank[name]
        gap = maximum(-2 * (x @ base.T) + (x * x).sum(1)[:, None] + (base * base).sum(1), 0)
        out += 0.6 / len(FIELDS) * exp(gap * (-0.5 / base.shape[1]))
    return out
