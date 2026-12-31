"""The classifier of the full design that reads the image (256 x 256 RGB, uint8) directly, without votes.
    t = measure(image)               26 tables of one galaxy, stacked over the galaxies for the next call
    p = predict(t, fit, new, y)      log probabilities of the ten classes for the rows new, from the rows fit
y holds the classes of the rows fit. The tables come from structure.py and from the functions below."""

import cv2 as cv
import numpy as np
from numpy import arange, arctan2, clip, cos, exp, hypot, log, maximum, median, minimum, roll, sin, sqrt
from scipy.special import log_softmax

from . import structure
from .classes import balance, calibrated, folds, near, ranks, ridge, standard
from .page import ANGLE, DIST, X, Y, pack, sample
from .structure import FAR, FLOW_A, FLOW_R, FLOW_U, FLOW_V, FLOW_X, FLOW_Y, RIM, SPEED, TRACK
from .structure import ellipse, posterior, project, read, region, smooth, unit

EDGE, MIDDLE_X, MIDDLE_Y = DIST > 55**2, X - 63.5, Y - 63.5
CIRCLES, BAND_R = np.geomspace(1.5, 55, 32).astype("f")[:, None], np.linspace(1, 22, 16, dtype="f")[:, None]


def moments(light, x, y):
    """Direction of the long axis, axis ratio and size of a map of light."""
    total = light.sum() + 1e-6
    xx, yy, xy = ((light * v).sum() / total for v in (x * x, y * y, x * y))
    trace, gap = xx + yy, hypot(xx - yy, 2 * xy)
    ratio = sqrt(max(float(trace - gap), 0) / (trace + gap + 1e-6))
    return 0.5 * arctan2(2 * xy, xx - yy), ratio, sqrt(trace)


# shape. Axis ratio, concentration, asymmetry and fine structure in seven apertures, and outlines at five levels.
# rings and winding. Light, colour and harmonics on 32 circles and on 32 ellipses, and how their phases turn.
# bands. Strength and direction of the texture at three scales and of the curvature at two, on 16 rings.
def simple(image):
    rgb = cv.resize(image, (128, 128), interpolation=cv.INTER_AREA).astype("f")
    gray = rgb.mean(2)
    sky, cx, cy = median(gray[EDGE]), 0.0, 0.0
    noise = 1.4826 * median(abs(gray[EDGE] - sky)) + 1
    light = maximum(cv.GaussianBlur(gray, (7, 7), 1.1) - sky - noise, 0)
    for width in (12, 6, 3):
        w = exp(-((MIDDLE_X - cx) ** 2 + (MIDDLE_Y - cy) ** 2) / (2 * width**2)) * light
        cx, cy = (clip((w * v).sum() / (w.sum() + 1e-6), -10, 10) for v in (MIDDLE_X, MIDDLE_Y))
    x, y = MIDDLE_X - cx, MIDDLE_Y - cy
    r2 = x * x + y * y
    angle, ratio, size = moments(light * exp(-r2 / (2 * 22**2)), x, y)
    peak, total = max(float(light[r2 < 8**2].max()), 1.0), (light * (r2 < 50**2)).sum() + 1
    turned = sample(light, 127 + 2 * cx - MIDDLE_X - 63.5, 127 + 2 * cy - MIDDLE_Y - 63.5)
    rough = abs(light - turned), abs(light - smooth(light, 2.0)), abs(gray - smooth(gray, 1.0))
    shape = [ratio, size, peak, peak / noise]
    for r in (3, 6, 10, 16, 24, 36, 50):
        inside = r2 < r * r
        w = light * inside
        (theta, q, width), norm = moments(w, x, y), w.sum() + 1
        shape += [q, width / r, norm / total, cos(2 * (theta - angle)) * (1 - q)]
        shape += [*((inside * v).sum() / norm for v in rough), hypot((w * x).sum(), (w * y).sum()) / (norm * r)]
    for level in (0.08, 0.15, 0.3, 0.5, 0.75):
        mask = (light > level * peak) & (r2 < 45**2)
        (theta, q, width), area = moments(mask, x, y), mask.sum()
        lines = cv.findContours(mask.astype("u1"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        shape += [np.log1p(area), q, width, cos(2 * (theta - angle)) * (1 - q), len(lines)]
        shape += [sum(cv.arcLength(c, True) for c in lines) / sqrt(area + 1)]

    rings, winding, co, si = [], [], cos(angle), sin(angle)
    for flat in (1, max(0.30, ratio)):
        u, v = CIRCLES * cos(ANGLE), CIRCLES * sin(ANGLE) * flat
        z = read(rgb, 63.5 + cx + u * co - v * si, 63.5 + cy + u * si + v * co) - median(rgb[EDGE], 0)
        value = z.mean(2)
        mean = value.mean(1)
        lit, base = maximum(mean, 0), maximum(mean, 0) + 2 * noise
        d = (value - mean[:, None]) / base[:, None]
        modes = np.fft.rfft(d)[:, 1:9] / 96
        amp = abs(modes)
        rings += [np.log1p(lit), np.log1p(lit / noise), value.std(1) / base, abs(d[:, :48] - d[:, 48:]).mean(1)]
        rings += [z.mean(1) / base[:, None], amp[:, :4], np.linalg.norm(amp[:, 4:], axis=1)]
        for lag in (2, 5, 10):
            product = modes[lag:, :4] * modes[:-lag, :4].conj()
            winding += [product.real, abs(product.imag)]
        for lo, hi in ((0, 32), (8, 32), (4, 24)):
            power = abs(np.fft.fft(modes[lo:hi, :6] * np.hanning(hi - lo)[:, None], 32, 0))
            left, right = power[1:13], power[-1:-13:-1]
            winding += [power[0], maximum(left, right), minimum(left, right)]

    # Turn the long axis level and enlarge the galaxy before the texture is measured.
    center = float(127.5 + 2 * cx), float(127.5 + 2 * cy)
    matrix = cv.getRotationMatrix2D(center, float(np.degrees(angle)), 1.20)
    matrix[:, 2] += 127.5 - np.asarray(center)
    level = cv.warpAffine(image, matrix, (256, 256), borderMode=cv.BORDER_REFLECT_101)
    gray, maps = cv.cvtColor(level, cv.COLOR_RGB2GRAY).astype("f"), []

    def shrink(*v):
        parts = (np.dstack(v[i : i + 3]) for i in range(0, len(v), 3))
        return np.dstack([cv.resize(part, (48, 48), interpolation=cv.INTER_AREA) for part in parts])

    fine = cv.GaussianBlur(gray, (5, 5), 0.9)
    medium = cv.GaussianBlur(fine, (9, 9), 1.7)
    for v in (gray - fine, fine - medium, medium - cv.GaussianBlur(medium, (15, 15), 3.0)):
        dx, dy = cv.Sobel(v, -1, 1, 0, scale=0.125), cv.Sobel(v, -1, 0, 1, scale=0.125)
        xx, yy, xy = shrink(dx * dx, dy * dy, dx * dy).transpose(2, 0, 1)
        power = xx + yy + 1
        maps += [log(power), (xx - yy) / power, 2 * xy / power]
    for width, sigma in ((5, 0.82), (13, 2.3)):
        v = cv.GaussianBlur(gray, (width, width), sigma)
        xx, xy, yy = (cv.Sobel(v, -1, 2 - i, i, scale=0.25) for i in range(3))
        trace, gap = xx + yy, cv.magnitude(xx - yy, 2 * xy)
        sign, spot = np.sign(trace), maximum(abs(trace) - gap, 0)
        line, saddle = minimum(abs(trace), gap), maximum(gap - abs(trace), 0)
        v = shrink(line, spot, saddle, sign * (xx - yy), 2 * sign * xy, sign * spot)
        v[..., 3:] /= v[..., [0, 0, 1]] + 0.5
        maps += [np.log1p(v[..., :3]), v[..., 3:]]
    z = sample(np.dstack(maps), 23.5 + BAND_R * cos(ANGLE), 23.5 + BAND_R * sin(ANGLE))
    c, s = cos(2 * ANGLE), sin(2 * ANGLE)
    for j in (1, 4, 7, 12, 18):
        a, b = z[..., j].copy(), z[..., j + 1].copy()
        z[..., j], z[..., j + 1] = a * c + b * s, abs(b * c - a * s)
    texture = np.hstack((z.mean(1), z.std(1), abs(z[:, :48] - z[:, 48:]).mean(1)))
    return dict(shape=pack(shape), rings=pack(*rings), winding=pack(*winding), bands=texture.ravel())


NEAR_R, NEAR_A = np.geomspace(3, 48, 12).astype("f")[:, None], FLOW_A[::2]


# patches. Light, colour, slopes, directions of edges and curvature at 288 points on 12 circles.
def points(rgb, light, noise, peak, row, col):
    w = maximum(light - noise, 0) * exp(-((X - col) ** 2 + (Y - row) ** 2) / 18)
    x, y = (k + ((v - k) * w).sum() / (w.sum() + 1) for k, v in ((col, X), (row, Y)))
    co, si, c2, s2 = (f(k * NEAR_A) for k in (1, 2) for f in (cos, sin))

    def at(image):
        return sample(image, x + NEAR_R * co, y + NEAR_R * si)

    c, gray = at(smooth(rgb, 1.1)), rgb.mean(2)
    z = c.mean(2)
    base = median(z, 1, keepdims=True)
    scale = maximum(base, 0) + 3 * noise
    out = [np.broadcast_to(log(NEAR_R), z.shape), z / peak, np.arcsinh(z / noise), (z - base) / scale]
    out += [(c[..., 0] - c[..., 2]) / scale, (c[..., 0] + c[..., 2] - 2 * c[..., 1]) / scale]
    out += [(z - roll(z, 12, 1)) / scale]
    for width in (0.8, 2.0, 5.0):
        s = smooth(gray, width)
        dx, dy = cv.Sobel(s, -1, 1, 0, scale=width / 8), cv.Sobel(s, -1, 0, 1, scale=width / 8)
        tensor = smooth(np.dstack((dx * dx + dy * dy, dx * dx - dy * dy, 2 * dx * dy)), width)
        power, a, b = at(tensor).transpose(2, 0, 1)
        u, v, norm = at(dx), at(dy), power + (noise * 0.5) ** 2
        out += [(co * u + si * v) / scale, abs((co * v - si * u) / scale), sqrt(maximum(power, 0)) / scale]
        out += [(a * c2 + b * s2) / norm, abs((b * c2 - a * s2) / norm), (z - at(s)) / scale]
        out += [at(cv.Laplacian(s, -1, scale=width**2)) / scale]
    return pack(np.dstack(out)).reshape(288, -1)


# Short lines of 17 slopes through 288 points of the grid of log radius and angle.
SPOTS, LAGS, AZIMUTHS = arange(5, 53, 4), arange(-5, 6, dtype="f"), arange(0, 96, 4)
SHIFTS = SPEED[:, None, None, None] * LAGS[:, None] * (float(log(TRACK[1, 0] / TRACK[0, 0])) / ANGLE[1])
LINES = np.broadcast_arrays(AZIMUTHS.astype("f") + SHIFTS, (SPOTS[:, None] + LAGS).astype("f")[..., None])
LINE_X, LINE_Y = (v.reshape(-1, 24) for v in LINES)


# tracks. Light and colour at these points, the light along the lines, and the same at the opposite point.
def tracks(rgb, light, noise, peak, x, y):
    s = smooth(light, 1.0)
    level = max(2.5 * (1.4826 * median(abs(s[RIM])) + 0.25), 1.25 * noise, 0.035 * peak)
    _, _, radius, b, angle = ellipse(region(s, level, x, y))
    a, co, si = clip(radius, 9, 50), cos(angle), sin(angle)
    u, v = a * TRACK * cos(ANGLE), a * TRACK * sin(ANGLE) * clip(b / radius, 0.28, 1)
    at = x + co * u - si * v, y + si * u + co * v
    z, c = sample(light, *at), sample(rgb, *at)
    med = median(z, 1, keepdims=True)
    scale = maximum(med, 0) + 2 * noise
    d = clip((z - med) / scale, -1, 1)
    crest = d - 0.25 * sum(roll(d, k, 1) for k in (-9, -5, 5, 9))
    red, green = (c[..., 0] - c[..., 2]) / scale, (c[..., 0] + c[..., 2] - 2 * c[..., 1]) / scale
    lines = sample(crest, LINE_X, LINE_Y, cv.BORDER_WRAP).reshape(17, 12, 11, 24)
    mean, ends = lines.mean(2), minimum(lines[:, :, :5].mean(2), lines[:, :, 6:].mean(2))
    best, out = mean.max(0), [np.broadcast_to(log(TRACK[SPOTS]), (12, 24))]
    for v in (z / peak, d, crest, red, green):
        v = v[SPOTS][:, AZIMUTHS]
        out += [v, roll(v, 12, 1), abs(v - roll(v, 12, 1))]
    out += [mean[0], best, mean.min(0), mean.std(0), lines.std(2).min(0), ends.max(0)]
    for k in (slice(1, 4), slice(4, 7), slice(7, 9)):
        a, b = mean[k].mean(0), mean[8:][k].mean(0)
        out += [maximum(a, b), minimum(a, b)]
    turned = roll(best, 12, 1)
    out += [turned, roll(mean[0], 12, 1), abs(best - turned), minimum(mean, roll(mean, 12, 2)).max(0)]
    return np.dstack(out).reshape(288, -1)


SLIT_X, SLIT_Y = np.meshgrid(np.linspace(-1.3, 1.3, 81, dtype="f"), np.linspace(-0.9, 0.9, 61, dtype="f"))
(FINE_Y, FINE_X), DISK_R = np.indices((256, 256), "f"), np.geomspace(0.065, 1.45, 24).astype("f")[:, None]
FIRST, SECOND = np.array([[1, 1, 1, 1, 2, 2, 2, 3, 3], [1, 2, 3, 4, 2, 3, 4, 3, 4]])


def place(x, y, a, u, v, angle):
    co, si = cos(angle), sin(angle)
    return x + a * (u * co - v * si), y + a * (u * si + v * co)


def parity(z):
    """The real part and the size of the imaginary part, which are the same in a mirror image."""
    return pack(z.real, abs(z.imag))


# axis. Brightness, offset, thickness, dust and asymmetry of cuts across the long axis, for two choices of the axis.
def across(image, x, y, a, q, angle, inner, phi, noise):
    out = [q, inner, cos(2 * (angle - phi)), abs(q - inner)]
    for direction in (angle, phi):
        z = maximum(sample(image, *place(x, y, a, SLIT_X, SLIT_Y, direction)) - noise, 0)
        for light in (z, z**2):
            flux, high = light.sum(0) + 0.001, light.max(0)
            middle = (light * SLIT_Y).sum(0) / flux
            thick = sqrt((light * (SLIT_Y - middle) ** 2).sum(0) / flux)
            cuts = [flux / flux.max(), abs(middle), thick, (high - light[30]) / (high + 1)]
            cuts += [abs(light - light[::-1]).sum(0) / flux, thick / (thick[37:44].mean() + 0.01)]
            cuts = np.stack([*cuts, high / (high.max() + 1)])
            left, right = (v.reshape(7, 8, 5).mean(2) for v in (cuts[:, 39::-1], cuts[:, 41:]))
            out += [*np.stack(((left + right) / 2, abs(left - right)), 1).ravel()]
    return pack(out)


# knots. The twelve strongest bright spots at three widths, with their distance, colour, contrast and winding.
def knots(image, blue, x, y, a, q, angle, noise):
    dx, dy, co, si, out = FINE_X - x, FINE_Y - y, cos(angle), sin(angle), []
    u, v = dx * co + dy * si, (dy * co - dx * si) / max(0.32, q)
    r = hypot(u, v) / a
    for width in (1.4, 3.5, 7.0):
        s = smooth(image, width)
        d = s - smooth(image, width * 2.2)
        sky = 1.4826 * median(abs(d[FAR][::4])) + 0.15
        found = (d == cv.dilate(d, np.ones((5, 5), "u1"))) & (r < 1.35) & (r > 0.12) & (s > noise) & (d > 2.5 * sky)
        h = d[found] / (1 + r[found] ** 2)
        order = np.argsort(-h)[:12]
        t, uu, vv, ss, color, h = (k[order] for k in (r[found], u[found], v[found], s[found], blue[found], h))
        phase, color, share, best = arctan2(vv, uu), color / (ss + noise), h / (h.sum() + 0.01), np.zeros((4, 5))
        best[: min(4, len(h))] = np.stack((t, share, h / (ss + noise), color, h / sky), 1)[:4]
        pair, dr, da = np.outer(share, share), log(t[:, None] / t), phase[:, None] - phase
        np.fill_diagonal(pair, 0)
        out += [found.sum(), h.sum() / (max(s.max(), 0) + noise + 1), *best.ravel()]
        out += [(pair * abs(color[:, None] - color)).sum(), (pair * abs(dr)).sum()]
        for speed in (0, 1, 2, 3, 5):
            for m in (1, 2, 3):
                one, two = ((cos(m * (da + way * dr)) * pair).sum() for way in (speed, -speed))
                out += [max(one, two), abs(one - two)]
    return pack(out)


# links. Nine maps of light, colour and contrast on 24 rings. Their means and scatter, and their products at the same
# place, on the next rays, on the opposite side and on rings farther out.
# phase. How the phases of the harmonics of light, colour and fine structure go together. A mirror image is the same.
def maps(images, color, noise, at):
    a, b, c, d, e = (sample(z, *at) for z in images)
    med = median(b, 1, keepdims=True)
    scale = maximum(med, 0) + 3 * noise
    light, blue = clip((b - med) / scale, -1.5, 1.5), clip(sample(color, *at) / (maximum(b, 0) + 3 * noise), -1, 1)
    fine, steps = (a - c) / scale, [clip((p - q) / scale, -1, 1) for p, q in ((a, b), (b, c), (c, d), (d, e))]
    odd, slope = abs(light - roll(light, 48, 1)), abs(roll(light, 2, 1) - roll(light, -2, 1))
    x = np.stack((light, blue, *steps, abs(fine), odd, slope))
    mean = x.mean(2, keepdims=True)
    x = x - mean
    spread = sqrt((x**2).mean(2, keepdims=True) + 0.015**2)
    x = x / spread
    links = [mean, spread]
    for shifts in ((0,), (6, -6), (48,)):
        p, *q = (roll(x, k, 2).reshape(9, 6, 384).swapaxes(0, 1) for k in (0, *shifts))
        i, j = np.triu_indices(9, int(shifts == (0,)))
        links.append((p @ (sum(q) / len(q)).swapaxes(1, 2) / 384)[:, i, j])
    links += [(x[:, :-lag] * x[:, lag:]).mean(2) for lag in (2, 5, 9)]

    f = np.fft.rfft(np.stack((light, blue, fine)))[:, :, :10] / 96
    f /= abs(f) + 0.018
    three = f[:, :, FIRST] * f[:, :, SECOND] * f[:, :, FIRST + SECOND].conj()
    phase = [parity(three[:, arange(24).reshape(6, 4)].mean(2))]
    for k in (1, 2):
        both = (f[0, :, 1:7] * f[k, :, 1:7].conj()).reshape(6, 4, 6)
        phase += [parity(both.mean(1)), abs(both).mean(1)]
    phase.append(parity(f[:, :, 2] * f[0, 3:12, 2].mean().conj()))
    phase += [parity(f[0, lag:, 1:5] * f[0, :-lag, 1:5].conj()) for lag in (2, 6, 10)]
    return pack(*links), pack(*phase)


# bends. The values behind the table flow at every second point, 64 for each of 432 points.
def bends(rgb):
    gray, color, out = rgb.mean(2), rgb[..., 2] - rgb[..., 0], [np.broadcast_to(log(FLOW_R), (18, 48))]
    floor = 5 + 2 * median(abs(gray[::4, ::4][(FLOW_X**2 + FLOW_Y**2)[::4, ::4] > 1.3]))
    for width in (1.0, 2.4, 5.5):
        g = smooth(gray, width)
        xx, xy, yy = (cv.Sobel(g, -1, 2 - i, i, ksize=3, scale=width**2 / 4) for i in range(3))
        gap, normal, base = hypot(yy - xx, 2 * xy), 0.5 * arctan2(-2 * xy, yy - xx), maximum(g, 0) + floor
        curve = 0.5 * (gap - xx - yy)
        crest = minimum(maximum(curve, 0), gap) / base
        sine, cosine = crest * sin(2 * normal), crest * cos(2 * normal)
        axis = 0.5 * arctan2(read(sine), read(cosine))

        def follow(way):
            u, v = FLOW_U - way * sin(axis), FLOW_V + way * cos(axis)
            to = 0.5 * arctan2(read(sine, u, v), read(cosine, u, v))
            dot, mid = cos(to - axis), read(crest, u, v)
            way = np.where(dot >= 0, 1, -1).astype("f") * way
            end = read(crest, u - way * sin(to), v + way * cos(to))
            return np.stack((mid, end, minimum(mid, end) * dot**2), 2)

        ends, z, b, u = (follow(-2 * width), follow(2 * width)), read(g), read(base), read(crest)
        short, long, med = minimum(*ends), maximum(*ends), median(z, 1, keepdims=True)
        lean, keep, blue = 2 * (axis - FLOW_A), minimum(short[..., 2], u), read(smooth(color, width)) / b
        both = minimum(u, roll(u, 24, 1))
        out += [np.arcsinh(z / floor), (z - med) / (maximum(med, 0) + floor), blue, u, read(curve) / b, read(gap) / b]
        out += [u * cos(lean), abs(u * sin(lean)), both, u - both, keep, keep * cos(lean), abs(sin(lean) * keep)]
        out += [keep * blue, minimum(u, long[..., 2]) - keep, short, long]
    return np.dstack(out)[:, ::2].reshape(432, -1).astype("f2")


def measure(image):
    rgb, light, noise, peak, row, col, x, y = structure.frame(image)
    out = structure.tables(image) | simple(image) | dict(patches=points(rgb, light, noise, peak, row, col))
    out["tracks"] = tracks(rgb, light, noise, peak, x, y)

    # The outer region gives the ellipse of the disk. The light near its centre gives the direction phi of the inside.
    mask = region(light, max(2.5 * noise, 0.06 * peak), x, y)
    _, _, radius, b, angle = ellipse(mask)
    dx, dy = X - x, Y - y
    w = maximum(light - noise, 0) * mask * exp(-(dx * dx + dy * dy) / max(radius, 5) ** 2)
    xx, yy, xy = ((w * v).sum() / (w.sum() + 1.0) for v in (dx * dx, dy * dy, dx * dy))
    gap, phi = hypot(xx - yy, 2 * xy), arctan2(2 * xy, xx - yy) / 2
    inner = sqrt((xx + yy - gap + 0.5) / (xx + yy + gap + 0.5))
    rgb = (image - median(image[FAR][::5], 0)).astype("f")
    x, y, a, q = 2 * x + 0.5, 2 * y + 0.5, clip(2 * radius, 16, 103), float(clip(b / radius, 0.17, 1))
    light, blue, flat = rgb.mean(2), rgb[..., 2] - rgb[..., 0], max(q, 0.31)
    images, color = [smooth(light, s) for s in (0.8, 1.7, 3.5, 7.0, 14.0)], smooth(blue, 1.6)
    noise, u, v = 1.4826 * median(abs(images[1][FAR][::3])) + 0.5, DISK_R * cos(ANGLE), DISK_R * sin(ANGLE)
    out["axis"] = across(images[1], x, y, a, q, angle, inner, phi, noise)
    out["knots"] = knots(light, color, x, y, a, q, angle, noise)
    out["links_disk"], out["phase_disk"] = maps(images, color, noise, place(x, y, a, u, v * flat, angle))
    out["links_sky"], out["phase_sky"] = maps(images, color, noise, place(x, y, a, u, v, phi))
    return out | dict(bends=bends(read(rgb, *place(x, y, a, FLOW_X, FLOW_Y * flat, angle))))


# Share of each table in the similarity of two galaxies. The ranks of the values in these tables add 0.2 in all.
SHARES = dict.fromkeys("shape rings winding bands core outline nuclei disk pitch arms".split(), 0.0108)
SHARES |= dict(tails=0.018, excess=0.018, deprojected=0.008, circular=0.008, coherence=0.008, flow=0.08)
SHARES |= dict.fromkeys("axis knots links_disk links_sky phase_disk phase_sky".split(), 0.02)
# The tables that decide between the two leading classes, for each of the ten classes.
READS = ["nuclei tails excess disk patches"] * 2 + ["shape outline core rings"] * 3
READS += ["deprojected circular coherence pitch arms tracks"] * 3 + ["shape outline core disk bands"] * 2


def mixture(x, rng, kinds):
    """Fit types of patches to standardized patches. A type is a Gaussian without covariances."""
    mu, var, prior = x[rng.choice(len(x), kinds, replace=False)], 1, 1 / kinds
    for step in range(12):  # Six steps give a patch to the nearest type. Six more share it among the types.
        nearest = (x @ mu.T - 0.5 * (mu * mu).sum(1)).argmax(1)
        p = np.eye(kinds, dtype="f")[nearest] if step < 6 else posterior(x, mu, var, prior)
        mass = p.sum(0)[:, None] + 1e-5
        mu = p.T @ x / mass
        var, prior = maximum(p.T @ (x * x) / mass - mu * mu, 0.14), mass[:, 0] / mass.sum()
    return mu, var, prior


def compress(v):
    """Take signed square roots, then limit the weight of each type and set the length to 1."""
    v = np.sign(v) * sqrt(abs(v))
    return unit((v / sqrt(maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-6))).reshape(len(v), -1)).astype("f")


def neighbours(z):
    """Last eight values of a patch against those inside, outside, beside, on the far side and at a larger width."""
    x = z[..., -8:].reshape(-1, 3, 10, 24, 8)
    beside, far = (roll(x, 1, 3) + roll(x, -1, 3)) / 2, roll(x, 12, 3)
    others = x[:, :, [0, *range(9)]], x[:, :, [*range(1, 10), 9]], beside, far, x[:, [1, 2, 2]]
    v = np.concatenate([v - x for v in others], 4).reshape(len(z), 720, -1)
    return v - v.mean(1, keepdims=True)


def vectors(table, ids, n):
    """Fisher vector of the patches of each galaxy, with types fitted to the first n. Cells also use neighbours."""
    cells, rng = table.shape[1] == 720, np.random.default_rng(1701)
    m, kinds, bank = min(n, 512 if cells else 1024), 96 if cells else 32, {}
    x = table[ids[rng.choice(n, m, replace=False)][:, None], rng.integers(table.shape[1], size=(m, 64))]
    x = x.reshape(-1, table.shape[2]).astype("f")
    if cells:
        bank["center"] = x[:, :80].mean(0)
        d = x[:, :80] - bank["center"]
        bank["axes"] = np.linalg.eigh(d.T @ d / len(d))[1][:, -32:].T.copy()
        x = project(x, bank)
    mean, scale, parts = x.mean(0), maximum(x.std(0), 1e-5), []
    mu, var, prior = mixture(structure.standard(x, mean, scale), rng, kinds)
    for rows in np.split(ids, range(64, len(ids), 64)):
        x = table[rows].reshape(-1, table.shape[2]).astype("f")
        z = structure.standard(project(x, bank) if cells else x, mean, scale)
        p, z = (v.reshape(len(rows), table.shape[1], -1) for v in (posterior(z, mu, var, prior), z))
        types, share = p.swapaxes(1, 2), prior[:, None]
        mass, (first, second) = types.sum(2, keepdims=True), np.split(types @ np.dstack((z, z * z)), 2, 2)
        spread = (second - 2 * mu * first + (mu * mu - var) * mass) / (var * sqrt(2))
        v = [np.dstack((mass - z.shape[1] * share, (first - mu * mass) / sqrt(var), spread))]
        parts.append([compress(k / sqrt(share)) for k in (v + [types @ neighbours(z)] if cells else v)])
    return [unit(v - v[:n].mean(0)) for v in map(np.vstack, zip(*parts))]


def weighted(x, gain):
    """Give more weight to the columns with a large gain, between 0.3 and 5 times the median."""
    w = clip(gain / max(median(gain), 1e-6), 0.3, 5) ** 0.75
    return x * sqrt(w / w.mean())


def relevant(x, y):
    """Weigh the columns by the share of their variance that lies between the classes."""
    d = x[: len(y)] - x[: len(y)].mean(0)
    between = sum((y == k).sum() * d[y == k].mean(0) ** 2 for k in np.unique(y))
    return weighted(x, between / maximum((d * d).sum(0), 1e-6))


def apart(x, yes):
    """Weigh the columns by the difference of the means of two classes."""
    a, b = x[: len(yes)][yes], x[: len(yes)][~yes]
    return weighted(x, (a.mean(0) - b.mean(0)) ** 2 + 1 / len(a) + 1 / len(b))


def predict(tables, fit, new, y):
    ids, n, k = np.r_[fit, new], len(fit), 0
    local, arc, *more = (v for name in ("patches", "tracks", "bends", "cells") for v in vectors(tables[name], ids, n))
    for share, v in zip((0.036, 0.036, 0.12, 0.16, 0.08), (local, arc, *more)):
        v = unit(relevant(v, y))
        k = k + share * (v @ v[:n].T)
    for name, share in SHARES.items():
        x = tables[name][ids]
        k += share * near(relevant(standard(x, n), y), n) + 0.2 / 22 * near(relevant(ranks(x, n), y), n)
    scores = np.zeros((len(ids), 10))
    for rows, test in folds(arange(n), n, len(ids)):
        target = np.eye(10)[y[rows]]
        scores[test] = ridge(k, rows, test, target - target.mean(0)) + target.mean(0)

    # Compare the two leading classes of each new galaxy again, with the labelled galaxies of these classes alone.
    top = np.sort(np.argsort(-scores[n:], 1, kind="stable")[:, :2], 1)
    for a, b in np.unique(top, axis=0):
        use, cases = np.flatnonzero((y == a) | (y == b)), n + np.flatnonzero((top == (a, b)).all(1))
        rows, m, yes = np.r_[use, cases], len(use), y[use] == a
        few, names = min(yes.sum(), (~yes).sum()), dict.fromkeys(f"{READS[a]} {READS[b]}".split())
        if few < 3:
            continue
        pair, fishers = 0, dict(patches=local, tracks=arc)
        for name in names:
            if name in fishers:
                v = fishers[name][rows]
                v = unit(apart(v - v[:m].mean(0), yes))
                pair = pair + v @ v[:m].T
            else:
                pair = pair + near(apart(standard(tables[name][ids[rows]], m), yes), m)
        pair = (pair / len(names) + k[np.ix_(rows, use)]) / 2
        margin = clip(ridge(pair, arange(m), arange(m, len(rows)), 2 * yes - 1, balance(yes)), -1, 1)
        one, two = scores[cases, a], scores[cases, b]
        change = 0.3 * few / (few + 8) * (maximum(one + two, 0) * margin - (one - two))
        scores[cases, a], scores[cases, b] = one + change, two - change
    return calibrated(scores, lambda x: log_softmax(x, 1), y)
