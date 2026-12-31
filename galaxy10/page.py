"""Fiducial classifier of the paper, for 256 x 256 RGB images (uint8) with the galaxy at the centre:
    model = load()
    x = np.array([[features(v, k) for k, v in enumerate(views(image))] for image in images])
    z = [measure(model, x[:, k]) for k in range(3)]
    p = predict(np.mean([sums(model, v) for v in z], 0), np.mean(z, 0), r, q, y)
gives the log probabilities of the ten classes for the rows q, from the labelled rows r with classes y."""

from pathlib import Path

import cv2 as cv
import numpy as np
from numpy import arange, arctan2, clip, cos, exp, hypot, log, maximum, median, minimum, pi, roll, sin, sqrt, zeros
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, log_softmax, logsumexp, softmax


def pack(*parts):
    return np.concatenate(parts, axis=None, dtype="f")


def views(image):
    def turn(deg, z, fill=median(image[arange(-3, 3)], (0, 1)).tolist() if image.ndim == 3 else 0):
        return cv.warpAffine(image, cv.getRotationMatrix2D((127.5, 127.5), deg, z), (256, 256), borderValue=fill)

    return [image, turn(22.5, 0.88), turn(-22.5, 1 / 0.88)[:, ::-1].copy()]


(Y, X), KERNEL, SKY = np.indices((128, 128), "f"), np.ones((7, 7), "u1"), []
DIST, CLOSING = (X - 63.5) ** 2 + (Y - 63.5) ** 2, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
for cover, zoom in zip(views(np.ones((256, 256), "f")), (1, 0.88, 1 / 0.88)):
    SKY.append((DIST > (54 * zoom) ** 2) & (cv.erode(cv.resize(cover, (128, 128)), KERNEL) == 1))


def sample(image, u, v, border=cv.BORDER_CONSTANT):
    return cv.remap(image, u.astype("f"), v.astype("f"), cv.INTER_LINEAR, borderMode=border)


ANGLE, RADII = arange(96, dtype="f") * (pi / 48), np.linspace(0.025, 1.6, 48, dtype="f")[:, None]
U, V, STEP, THETA, RAYS = RADII * cos(ANGLE), RADII * sin(ANGLE), pi / 48, arange(96) * (pi / 48), arange(96) * pi / 48
DISK, BULGE = np.array([0.15, 0.24, 0.36, 0.55, 0.85], "f"), np.array([0.04, 0.075, 0.14, 0.24], "f")

LOG, PITCH = np.linspace(log(0.14), log(2.1), 48), np.array([9, 12, 15, 18, 22, 27, 33, 41, 51])
RATES, ROWS, BANDS = 1 / np.tan(np.deg2rad(np.r_[PITCH, -PITCH])), arange(8), arange(48).reshape(8, 6)
BAND, OTHER = arange(48) // 6, abs(arange(48) - BANDS.mean(1)[:, None]) > 3.5


def bumps(centers, width):
    return exp(-0.5 * ((LOG[:, None] - centers) / width) ** 2)


def arm_filters():
    design, phase = zeros((19, 7, 48, 8), complex), exp(-1j * RATES[:, None, None] * arange(7)[:, None] * LOG)
    design[:, :5:2, :, :5] = np.array([1, 0.75, 0.3])[:, None, None] * bumps(np.linspace(-1.9, 0.65, 5), 0.42)
    amps = np.array([0, 0.32, 1, 0.85, 0.6, 0.45, 0.35])[:, None]
    design[1:, ..., 5:] = (phase * amps)[..., None] * bumps(np.linspace(-1.4, 0.15, 3), 0.56)
    rhs = design.conj().swapaxes(-1, -2) * OTHER[:, None, None, None]
    fit, blocks = np.linalg.solve(rhs @ design + 1.5 * np.eye(8), rhs), design[:, :, BANDS].transpose(2, 0, 1, 3, 4)
    return (v.astype("F", order="C") for v in (fit, rhs, blocks @ fit, phase[:, 2:5].conj().swapaxes(0, 1)))


(SOLVE, RHS, PROJ, WAVE), ENVELOPE, BAR = arm_filters(), bumps(-0.35, 0.75).ravel(), bumps(-1.1, 0.48).ravel()
SMOOTH, ZONES = bumps(LOG, 0.31) * OTHER[BAND], OTHER[:, None] * np.eye(3)[arange(48) // 16].T * ENVELOPE
SMOOTH, ZONES = SMOOTH / SMOOTH.sum(1, keepdims=True), ZONES / (1 + (ZONES * ENVELOPE).sum(2, keepdims=True))
BAR_FIT, ARM = (OTHER * x / (1 + (OTHER * x**2).sum(1, keepdims=True)) for x in (BAR, ENVELOPE))


def bands(*maps):
    return np.asarray(maps).reshape(-1, 576).mean(1)


def patterns(grid, detail, noise, out):
    light, base, red, wide = grid[..., 0], grid[..., 1], grid[..., 2] - grid[..., 4], grid[..., 5:]
    scale, signal = 2 * noise + 0.18 * base, np.stack((light, wide[..., 0], wide[..., 2]))
    coeff = (np.fft.rfft(clip((signal - base) / scale, -3, 3))[..., :7] / 96).astype("F")

    h, radial, fixed = coeff[0].T[..., None], coeff[..., 0].real @ SMOOTH.T, coeff[..., 2] @ BAR_FIT.T
    gain = ((RHS @ h).conj() * (SOLVE @ h)).real.sum((-1, -2))[..., 1:]
    extra, red = gain - gain[:, :1], clip(red / (scale * 3), -3, 3)
    best = (extra.sum(-1) - np.float32(0.25) * (arange(19) > 0)).argmax(1)
    fitted = (PROJ[ROWS, [zeros(8, int), best]] @ h)[..., 0].swapaxes(2, 3).reshape(2, 48, 7)
    models = maximum(base + scale * np.fft.irfft(fitted * 96, 96).astype("f"), 0)
    out[1564], (before, after) = extra[6, best[6], 2], clip((light - models) / scale, -6, 6)
    spectra, z = np.fft.rfft([before, after, before - after])[..., 1:7] / 96, clip((light - models[1]) / scale, -8, 8)
    out[1575:1767].reshape(3, 64)[:, :48] = sqrt((abs(spectra) ** 2).reshape(3, 8, 6, 6).mean(2)).reshape(3, 48)
    gain, odd = before**2 - after**2, (before - roll(before, 48, 1)) ** 2 - (after - roll(after, 48, 1)) ** 2
    out[1799:1815], out[1847:1863] = (bands(d > 0.25, d < -0.25) for d in (gain, odd))
    out[1823:1831], mirror = bands(maximum(odd, 0)), roll(z, 48, 1)
    out[1863:1871], out[1879:1903] = bands(z), bands(abs(z), abs(z - mirror), abs(z + mirror))
    excess, deficit, odd = (maximum(v - 0.75, 0).reshape(8, 6, 96) for v in (z, -z, z - mirror))
    out[1965:2021] = pack(abs(np.fft.rfft(excess.mean(1))[:, 1:7]) / 96, deficit.mean(1).sum(1) / 96)
    side, out[2029:2037] = odd.mean(1), bands(-z > 1.5)
    out[2139:2147], out[2161:2169] = abs(side @ exp(1j * THETA) / (side.sum(1) + 1)), bands(red * odd.reshape(48, 96))

    stationary = (radial[..., None] + 2 * (fixed[:, BAND, None] * BAR[:, None] * exp(2j * THETA)).real).astype("f")
    waves, bar = coeff[..., 2:5].transpose(0, 2, 1)[:, :, None] * WAVE, BAR * WAVE[0]
    fit, zones = waves @ ARM.T, (waves @ ZONES.reshape(24, 48).T).reshape(3, 3, 18, 8, 3)
    observed, fit[:, 0] = median(abs(zones[0]), -1), fit[:, 0] - fixed[:, None] * (bar @ ARM.T)
    zones[:, 0] -= fixed[:, None, :, None] * (bar @ ZONES.reshape(24, 48).T).reshape(18, 8, 3)
    unit = fit[0] / (abs(fit[0]) + 1e-7)
    proj, strength = (zones * unit.conj()[..., None]).real, minimum(abs(fit[0]), observed)
    support = maximum(median(proj, -1), 0)
    score = minimum(strength, support[0]) * sqrt((minimum(support[1], support[2]) + 0.025) / (support.max(0) + 0.025))
    (m, k), allowed = divmod(score.reshape(-1, 8).argmax(0), 18), score.max((0, 1)) > 0.045
    amp, out[2390] = clip((fit * unit.conj()).real, 0, support)[:, m, k, ROWS], abs(fixed[1, 2])
    phase = unit[m, k, ROWS][BAND, None] * WAVE[m[BAND], k[BAND], arange(48), None].conj()
    wave, out[2493] = (phase * exp(1j * (m[BAND, None] + 2) * THETA)).real, proj[0, m[2], k[2], 2, 2] * allowed[2]
    arms = (2 * (amp * allowed)[:, BAND, None] * ENVELOPE[:, None] * wave).astype("f")

    colors = [v for x in (wide, detail) for v in (x[..., 0] - x[..., 2], x[..., 1] - x.mean(2))]
    for slot, ch in zip(out[2560:2848].reshape(4, 72), clip(np.stack(colors) / (base + 6 * noise), -2, 2)):
        v = ch - ch.mean(1, keepdims=True)
        slot[:8], slot[16:40] = bands(ch), bands(v * v, abs(v - roll(v, 48, 1)), abs(v - roll(v, 4, 1)))
    a, r, b = clip((signal - maximum(0, base + scale * (stationary + arms))) / scale, -6, 6)
    delta, copies = r - b, np.stack([roll(b, i, 1) for i in (24, 48, 72)])
    for slot, v in ((out[2848:], a), (out[3160:], clip(delta, -6, 6))):
        slot[:8], slot[48:56] = bands(v), bands(maximum(minimum(v, roll(v, 48, 1)), 0))
    out[2976:2984], out[2992:3000] = bands(maximum(-r, 0)), bands((r - roll(r, 48, 1)) ** 2)
    out[3136:3144], out[3152:3160] = bands(abs(b - copies.mean(0))), bands(maximum(minimum(b, copies.min(0)), 0))
    out[3296:3304] = bands(maximum(-delta, 0) * maximum(a, 0))
    return models.transpose(1, 2, 0)


def mean_over(values, lo, hi):
    prefix = np.r_[zeros((1, *values.shape[1:])), values.cumsum(0)]
    return ((prefix[hi] - prefix[lo]).T / (hi - lo)).T


CROSS_R, TRACK_R = (np.geomspace(a, b, 48).astype("f") for a, b in ((0.13, 1.21), (0.105, 1.6)))
CROSS_DU, TRACK_DU = log(CROSS_R[1] / CROSS_R[0]), float(log(TRACK_R[1] / TRACK_R[0]))


def contrast(z, noise):
    med = median(z, 1, keepdims=True)
    return (z - med) / maximum(noise, 0.08 * abs(med))


def crossings(x):
    i, j = np.nonzero(abs(x) > 1)
    return np.bincount(i[1:][(np.diff(i) == 0) & np.diff(x[i, j] > 0)], minlength=len(x))


def pitch(b):
    b, out = (b + roll(b, -1, 1) + roll(b, 1, 1)) / 3, []
    for image in (b, b - (roll(b, 10, 1) + roll(b, -10, 1)) / 2):
        for patch in (image[:24], image[12:36], image[24:], image):
            rays, rings, z = crossings(patch.T), (crossings(patch) + 1) // 2 * 2, np.arcsinh(patch)
            r, a = rays.mean() / ((len(patch) - 1) * CROSS_DU), rings.mean() / (2 * pi)
            dr, da = abs(np.diff(z, axis=0)).mean() / CROSS_DU, abs(z - roll(z, 1, 1)).mean() / STEP
            out += [r, a, arctan2(a, r), rays.std(), (rays >= 2).mean(), (rings >= 4).mean(), dr, da, arctan2(da, dr)]
    return out


def arcs(x, level):
    n, labels, boxes, centers = cv.connectedComponentsWithStats(np.tile((x > level).astype("u1"), (1, 5)))
    (left, _, width, height, size), (x0, y0) = boxes.T, centers.T
    keep = (x0 >= 192) & (x0 < 288) & (left > 0) & (left + width < 480) & (size >= 9)
    (rr, cc), group = np.nonzero(keep[labels]), labels[keep[labels]]
    u, v = (rr - y0[group]) * TRACK_DU, (cc - x0[group]) * STEP
    du, dv, cross = (np.bincount(group, z, n)[keep] for z in (u * u, v * v, u * v))
    slope, align = abs(cross / (du + 1e-6)), abs(cross / sqrt(du * dv + 1e-9))
    span, arc, a, y, size = height[keep] * TRACK_DU, width[keep] * STEP, x0[keep] * STEP, y0[keep], size[keep] / x.size
    radial, w = span * exp(-arc) * clip((34 - y) / 18, 0, 1), size / (size.sum() + 1e-9)
    pair = (0.5 - 0.5 * cos(a[:, None] - a)) ** 4 * exp(-abs(y[:, None] - y) / 6)
    paired = (pair * minimum(radial[:, None], radial)).max(initial=0)
    out = [0, paired, radial.max(initial=0), len(size), size.sum(), size.max(initial=0)]
    out += [0, w @ span, 0, w @ arc, 0, w @ (align * minimum(arc, slope * span)), w @ align, 0]
    return out + [w @ np.arctan(slope), w @ arctan2(span, arc), w @ y, w @ (size / (span * arc)), w @ abs(arc - span)]


def edges(z, s):
    dr, da = (z[2 * s :] - z[: -2 * s]) / (2 * s * TRACK_DU), (roll(z, -s, 1) - roll(z, s, 1))[s:-s] / (2 * s * STEP)
    mag, sign, bins = hypot(dr, da), np.sign(-da * dr), minimum((arctan2(abs(da), abs(dr)) * 16 / pi).astype(int), 7)
    idx = (8 * (arange(s, 48 - s)[:, None] // 8) + bins).ravel()
    weights = mag, mag * sign, minimum(mag, roll(mag, 48, 1)) * (sign * roll(sign, 48, 1) > 0)
    hist = np.array([np.bincount(idx, w.ravel(), 48).reshape(6, 8) for w in weights])
    dist, net, same = hist / (hist[0].sum(1, keepdims=True) + 96)
    return pack(dist, abs(net), same, abs(net.sum(0)), abs(net.sum(1)), abs(np.diff(net.T)).mean(0))


def features(image, view=0):
    sky, rgb, out = SKY[view], cv.resize(image, (128, 128), interpolation=cv.INTER_AREA).astype("f"), zeros(5496, "f")
    rgb -= median(rgb[sky], 0)
    light, red = cv.GaussianBlur(rgb.mean(2), (7, 7), 1.1), rgb[..., 0] - rgb[..., 2]

    row, col = divmod(((maximum(light, 0) + 0.01) * exp(-DIST / 242)).argmax(), 128)
    (dy, dx), (v, u) = np.indices((9, 9), "f").reshape(2, 81, 1, 1) / 2 - 2, np.indices((25, 25), "f") - 12
    patch = sample(light, (col + dx + u).reshape(-1, 25), (row + dy + v).reshape(-1, 25))
    z, window = maximum(patch.reshape(81, 25, 25), 0), exp(-(u**2 + v**2) / 90)
    error, norm = (abs(z - z[:, ::-1, ::-1]) * window).sum((1, 2)), (z * window).sum((1, 2))
    best, peak = (error / (norm + 1) + 0.001 * (dx**2 + dy**2).ravel()).argmin(), max(float(light[row, col]), 1)
    x, y, noise = float(col + dx.flat[best]), float(row + dy.flat[best]), 1.4826 * median(abs(light[sky])) + 0.5

    def ellipse(f, floor):
        mask = cv.morphologyEx((light > max(f * peak, floor * noise)).astype("u1"), cv.MORPH_CLOSE, CLOSING)
        mask[round(y), round(x)] = 1
        area = cv.floodFill(mask, None, (round(x), round(y)), 2, flags=8)[0]
        m = cv.moments((mask == 2).astype("u1"), True)
        xx, yy, xy = m["mu20"] / area + 1 / 12, m["mu02"] / area + 1 / 12, 2 * (m["mu11"] / area)
        total, diff, angle = xx + yy, hypot(xx - yy, xy), arctan2(xy, xx - yy)
        r, b = sqrt(2 * (total + diff)), sqrt(max(2 * (total - diff), 0))
        return r, b / r, (1 - b / r) * exp(1j * angle), hypot(m["m10"] / area - x, m["m01"] / area - y), mask == 2

    outer, mid, inner = (ellipse(f, 2.8) for f in (0.055, 0.16, 0.46))
    r, angle = float(clip(outer[0], 8, 51)), np.angle(outer[2] + mid[2]) / 2
    q, co, si = float(clip(0.6 * outer[1] + 0.4 * mid[1], 0.14, 1)), cos(angle), sin(angle)
    qb, blur = max(q, (1 + inner[1]) / 2), 1.25 / r
    samples = sample(light, x + r * (U * co - V * q * si), y + r * (U * si + V * q * co))

    def radii(u, v):
        return (sqrt(u * u + (v / ratio) ** 2 + blur**2) - blur for ratio in (q, qb))

    med, dx, dy = median(samples, 1, keepdims=True), X - x, Y - y
    scale, (rd, rb) = 2 * noise + 0.12 * maximum(med, 0), radii(U, V * q)
    z, w = samples.clip(med - 2 * scale, med + 2 * scale).ravel(), np.repeat((RADII + 0.1) / (scale + 0.04 * peak), 96)
    d, b = exp(-rd.ravel() / DISK[:, None]).astype("d"), ((1 + rb.ravel() / BULGE[:, None]) ** -2).astype("d")
    for _ in range(2):
        dw, bw = d * w, b * w
        dd, bb, db = (dw * d).sum(1)[:, None] + 1e-8, (bw * b).sum(1) + 1e-8, dw @ b.T
        dz, bz, det = (dw * z).sum(1)[:, None], (bw * z).sum(1), maximum(dd * bb - db**2, 1e-10)
        a, c, a0, c0 = (dz * bb - bz * db) / det, (bz * dd - dz * db) / det, maximum(dz / dd, 0), maximum(bz / bb, 0)
        both, keep = (a >= 0) & (c >= 0), a0 * dz > c0 * bz
        a, c = np.where(both, a, np.where(keep, a0, 0)), np.where(both, c, np.where(keep, 0, c0))
        i, j = divmod((2 * (a * dz + c * bz) - a * a * dd - c * c * bb - 2 * a * c * db).argmax(), len(b))
        err = (samples.ravel() - a[i, j] * d[i] - c[i, j] * b[j]).reshape(48, 96)
        w = w / (1 + (err / (2 * scale)).ravel() ** 2)
    rd, rb = radii(((dx * co + dy * si) / r).astype("f"), ((dy * co - dx * si) / r).astype("f"))
    model = np.float32(a[i, j]) * exp(-rd / DISK[i]) + np.float32(c[i, j]) * (1 + rb / BULGE[j]) ** -2
    out[1:12] = qb, r, DISK[i], 0, 0, c[i, j] / peak, 0, np.log1p(peak / noise), abs(err).mean() / peak, 0, outer[1]
    out[[14, 17, 18, 19, 21]] = mid[0] / r, mid[3] / r, inner[0] / r, inner[1], inner[3] / r

    def polar(field, u=exp(LOG[:, None]) * cos(THETA), v=exp(LOG[:, None]) * sin(THETA), ratio=q):
        return sample(field, x + co * r * u - si * r * v * ratio, y + si * r * u + co * r * v * ratio)

    z, col = np.float32(clip((light - model) / (noise + 0.09 * model), -8, 8)), clip(red / (model + 4 * noise), -2, 2)
    bright, d, c = polar(np.dstack((light / peak, z, col)), U, V).transpose(2, 0, 1)
    power, stats = abs(np.fft.rfft(d) / 96), zeros((17, 48), d.dtype)
    stats[[0, 1, 2, 3, 5]] = bright.mean(1), c.mean(1), c.std(1), d.mean(1), maximum(d, 0).mean(1)
    stats[8:11] = abs(d + roll(d, 48, 1)).mean(1) / 2, abs(d - roll(d, 3, 1)).mean(1), (c * d).mean(1)
    stats[11], stats[12:] = sqrt((power[:, 6:17] ** 2).sum(1)), power[:, 1:6].T
    out[22:430] = pack(stats.reshape(-1, 4).mean(1), stats.reshape(-1, 4).max(1))

    twist, radii = 1 / np.tan(np.deg2rad([8, 11, 14, 18, 23, 29, 36, 45, 57])), np.geomspace(0.1, 1.45, 48)[:, None]
    for slots, ratio in ((out[430:799], q), (out[799:1045], 1)):
        coeff = np.fft.rfft(polar(z, radii * cos(RAYS), radii * sin(RAYS), ratio))[:, 1:6].T / 96
        for slot, lo in zip(slots.reshape(-1, 123), (0, 14, 24)):
            wave = exp(1j * np.outer(arange(1, 6), np.r_[-twist, twist])[..., None] * log(radii[lo : lo + 28, 0]))
            a, wave = coeff[:, lo : lo + 28], wave - wave.mean(2, keepdims=True)
            wave /= sqrt((abs(wave) ** 2).mean(2, keepdims=True))
            p, n = np.split(abs((a[:, None] * wave).mean(2)), 2, 1)
            amp, b, h = abs(a).mean(1), abs(a.mean(1)), abs((p - n).sum(0))
            slot[:] = pack(amp, b, b / (amp + 0.01), maximum(p, n), abs(p - n), h, h / (p.sum(0) + n.sum(0) + 0.01))

    grid = polar(np.dstack((light, model, rgb, cv.GaussianBlur(rgb, (0, 0), 1.1))))
    fit, dx, dy = patterns(grid, polar(cv.GaussianBlur(rgb, (0, 0), 0.55)), noise, out), (X - x) / r, (Y - y) / r
    u, v, d = dx * co + dy * si, (-dx * si + dy * co) / q, hypot(X - x, Y - y) / r
    angle, row = arctan2(v, u) * 96 / (2 * pi) % 96, (log(maximum(hypot(u, v), 0.01)) - LOG[0]) / (LOG[1] - LOG[0])
    inside, fit = (row >= 0) & (row <= 47), sample(fit, angle, row, cv.BORDER_WRAP)[..., 1]
    residual, blur = (light - fit) / (noise + 0.09 * fit), cv.GaussianBlur(light, (0, 0), 1.6)
    for index, mask in ((2244, residual > 3.2), (2271, -residual > 1.8)):
        out[index] = (cv.connectedComponentsWithStats((inside & mask).astype("u1"))[2][1:, 4] >= 4).sum()

    region, flux, limit = (d < 1.65) & (d > 0.07), r**2 * q + 1, max(3.5 * noise, 0.075 * peak)
    turned = cv.remap(np.dstack((z, light)), 2 * x - X, 2 * y - Y, cv.INTER_NEAREST)
    for blocks, field in zip(out[1168:1330].reshape(3, 2, 27), (z, -z, z - turned[..., 0])):
        for block, level in zip(blocks, (1.8, 3.2)):
            count, labels, stats, _ = cv.connectedComponentsWithStats((region & (field > level)).astype("u1"))
            keep, mass = np.flatnonzero(stats[1:, 4] >= 4) + 1, np.bincount(labels.ravel(), field.ravel(), count)
            order = keep[np.argsort(-mass[keep])]
            block[:2] = len(order), mass[order].sum() / flux
            for slot, k in zip(block[2:26].reshape(3, 8), order):
                left, top, w, h, area = stats[k]
                m = cv.moments((labels[top : top + h, left : left + w] == k).astype("u1"), True)
                slot[:4] = mass[k] / flux, area / r**2, 0, sqrt((m["mu20"] + m["mu02"] + area / 6) / area) / r

    good = (blur == cv.dilate(blur, KERNEL)) & (d > max(5 / r, 0.18)) & (d < 1.75) & (z > 1) & (blur > limit)
    for k in np.argsort(-(blur[good] / (1 + d[good] ** 2)))[:1]:
        out[1334], out[1336] = model[good][k] / peak, turned[..., 1][good][k] / peak

    outer, inner = ellipse(0.055, 2.5), ellipse(0.13, 2.5)
    radius, angle = float(clip(outer[0], 9, 50)), np.angle(outer[2] + inner[2]) / 2
    q, c, s = float(clip((2 * outer[1] + inner[1]) / 3, 0.34, 1)), cos(angle), sin(angle)
    img, mask = np.dstack((light, cv.GaussianBlur(rgb, (5, 5), 0.95)[..., ::2])), outer[4]
    u, v, r = X[mask] - x, Y[mask] - y, radius * np.r_[arange(1, 34, dtype="f") / 32, CROSS_R, TRACK_R][:, None]
    if len(u) >= 64:
        red, w = img[..., 1][mask], (c * u + s * v) + 1j * (c * v - s * u) / q
        bins, sq = np.searchsorted(-np.quantile(red, 1 - np.geomspace(0.01, 1, 17)[1:-1]), -red), w * w
        xx, xy, power, n = (np.bincount(bins, z, 16) for z in (sq.real, sq.imag, abs(w) ** 2, None))
        moment, radius, stop = (xx + 1j * xy) / (power + 1), sqrt(power / (n + 1)), arange(3, 14)
        vector, outside = mean_over(moment, stop // 3, stop + 1), (moment[stop + 1] + moment[stop + 2]) / 2
        drop, out[3394] = mean_over(abs(moment), stop // 3, stop + 1) - abs(outside), abs(vector - outside).mean()
        penalty = 1 - (1 - q) * (1 - vector.real / (abs(vector) + 1e-5)) / 2
        out[3376] = (abs(vector) * maximum(drop, 0) * penalty * (radius[stop] >= 4)).max()

    for grid, ratio in enumerate((q, 1)):
        u, v = r * cos(ANGLE), r * sin(ANGLE) * ratio
        slit, annuli, table = np.split(sample(img, x + c * u - s * v, y + s * u + c * v), (33, 81))
        wings = np.stack([(roll(slit, d, 1) + roll(slit, -d, 1)) / 2 for d in (7, 14)])
        h, ends = ((slit - wings) / (maximum(0, wings) + maximum(0, slit) + 4 * noise)).mean(0), arange(6, 22)
        inner, outer = mean_over(h, ends // 3, ends), mean_over(h, ends + 1, ends + 1 + ends // 2)
        line, drop = (minimum(v[:, :48], v[:, 48:]) for v in (inner, inner - outer))
        bar, slots = maximum(line, 0) * maximum(drop, 0), out[3396:3600].reshape(2, 3, 34)[grid]
        slots[0, 8] = h[3:6, bar[..., 0].argmax() % 48 :: 48, 0].mean(1).mean()
        slots[:, 18:] = np.r_[bar, line].max(1).reshape(16, 2, 3).mean(1).T

        out[3600:3888].reshape(2, 2, 72)[grid] = [pitch(contrast(annuli[..., k], noise)) for k in (0, 2)]
        (total, red), start = (contrast(table[..., k], 2 * noise) for k in (0, 1)), 4192 + 652 * grid
        out[3888:4192].reshape(2, 8, 19)[grid] = [arcs(x, t) for x in (total, red) for t in (0.35, 0.7, 1.4, 2.8)]
        out[start : start + 326] = pack(*(edges(np.arcsinh(total), step) for step in (1, 3)))
    out[5333:] = edges(np.arcsinh(contrast(table[..., 2] - table[..., 1], 2 * noise)), 3)
    return out


YES = [0, 1], [1], [2, 3, 4], [4], [2], [8, 9], [9], [5], [6]
NO = range(2, 10), [0], range(5, 10), [2, 3], [3], [5, 6, 7], [8], [6, 7], [7]
TREE = np.array([np.isin(arange(10), no).astype(int) - np.isin(arange(10), yes) for yes, no in zip(YES, NO)])
MIX, SLOPE = (v.ravel() for v in np.meshgrid(arange(6) / 5, (1, 2, 3, 4, 6, 8)))


def load(path=Path(__file__).with_name("classifier.npz")):
    return dict(np.load(path))


def measure(model, raw):
    return np.arcsinh(clip((raw[:, model["columns"]] - model["mean"]) / model["spread"], -12, 12)) / model["scale"]


def sums(model, z):
    out, b, cuts = zeros((len(z), 16)), model["examples"].astype(float), arange(4096, len(z), 4096)
    for block, a in zip(np.split(out, cuts), np.split(z.astype(float), cuts)):
        dot, norm = a @ b.T, np.einsum("ij,ij->i", a, a)[:, None] + np.einsum("ij,ij->i", b, b)
        block[:] = (dot + exp(-maximum(norm - 2 * dot, 0))) / 2 @ model["left"] @ model["right"] + model["intercept"]
    return clip(out, 0, 1)


def gaussian(x, n):
    z = (x - x[:n].mean(0)) / maximum(x[:n].std(0), 1e-6)
    norm = (z * z).sum(1)
    return exp(-0.5 * maximum(norm[:, None] + norm[:n] - 2 * z @ z[:n].T, 0) / z.shape[1])


def learned(s, z, contrast, y):
    n, rows, new, labels = len(y), arange(len(y)), arange(len(y), len(s)), np.eye(10)[y]
    k = 0.75 * gaussian(s, n) + 0.25 * gaussian(z, n) + 0.1 * np.eye(len(s), n)
    ten, nine, first = (zeros((len(s), m)) for m in (10, 9, 9))

    def regress(fit, test, target, mean=0):
        return k[np.ix_(test, fit)] @ cho_solve(cho_factor(k[np.ix_(fit, fit)]), target - mean) + mean

    def calibrated(scores, fn, grid=2.0 ** arange(-2, 6.01, 0.25)):
        return fn(scores[n:] * grid[np.argmin([-fn(scores[:n] * t)[rows, y].mean() for t in grid])])

    for train, hold in [(rows[rows % 5 != f], rows[rows % 5 == f]) for f in range(5)] + [(rows, new)]:
        ten[hold] = regress(train, hold, labels[train], labels[train].mean(0))
        for j, (side, c) in enumerate(zip(TREE[:, y], contrast.T)):
            fit, test = train[side[train] != 0], new if hold is new else hold[side[hold] != 0]
            a, b = c[fit[side[fit] < 0]], c[fit[side[fit] > 0]]
            high, low = (a.sum() + 0.5) / (len(a) + 1), (b.sum() - 0.5) / (len(b) + 1)
            prior = np.tanh((c - (high + low) / 2) / max(0.18, (high - low) / 2))
            first[test, j], nine[test, j] = prior[test], prior[test] if side.any() else 0
            nine[test, j] += regress(fit, test, -side[fit] - prior[fit]) if len(a) and len(b) else 0
    nine = calibrated(nine, lambda x: np.where(TREE, -np.logaddexp(0, x[..., None] * TREE), 0).sum(1))
    return log_softmax((calibrated(ten, lambda x: log_softmax(x, 1)) + nine) / 2, 1), first[n:]


def predict(s, z, r, q, y):
    (s, z), n = (np.asarray(v, float)[np.r_[r, q]] for v in (s, z)), len(r)
    a, b = s[:, [1, 2, 3, 7, 5, 8, 10, 12, 14]], s[:, [0, 1, 4, 5, 6, 9, 11, 13, 15]]
    a[:, 0], b[:, 3] = a[:, 0] + s[:, 2], b[:, 3] + s[:, 6]
    contrast = np.divide(a - b, a + b, out=np.zeros_like(a), where=a + b > 0)
    (term, first, out), (left, right) = (zeros((len(s), m)) for m in (10, 9, 10)), np.array_split(arange(n), 2)
    for fit, test in ((right, left), (left, right), (arange(n), arange(n, len(s)))):
        term[test], first[test] = learned(*(v[np.r_[fit, test]] for v in (s, z, contrast)), y[fit])
    for prior, side, yes, no in zip(first.T, TREE[:, y], YES, NO):
        use, odds = side != 0, logsumexp(term[:, yes], 1) - logsumexp(term[:, no], 1)
        logits = odds[:, None] * (1 - MIX) + prior[:, None] * MIX * SLOPE
        loss = np.logaddexp(0, side[use, None] * logits[:n][use]).sum(0)
        p = (expit(logits) * softmax(-loss)).sum(1, keepdims=True).clip(1e-9, 1 - 1e-9)
        out[:, yes], out[:, no] = out[:, yes] + log(p), out[:, no] + np.log1p(-p)
    return out[n:]
