"""All 5,496 named features of a 256 x 256 RGB image (uint8) with the galaxy at the centre.
    x = np.array([named(v, k) for k, v in enumerate(views(image))])
gives them for the three views of page.py, which computes the 256 of them that the classifier reads."""

import cv2 as cv
import numpy as np
from numpy import arange, arctan2, clip, cos, exp, hypot, log, maximum, median, minimum, pi, roll, sin, sqrt, zeros

from .page import ANGLE, ARM, BAND, BAR, BAR_FIT, BULGE, CLOSING, CROSS_R, DISK, DIST, ENVELOPE, KERNEL, LOG, PROJ
from .page import RADII, RATES, RAYS, RHS, ROWS, SKY, SMOOTH, SOLVE, STEP, THETA, TRACK_DU, TRACK_R, U, V, WAVE, X, Y
from .page import ZONES, bands, contrast, edges, mean_over, pack, pitch, sample

# The first column of each family, its name and its contents in order. A band is a range of radius.
#    0 profile     Axis ratios, size, scales and amplitudes of the disk and the bulge, share of the bulge, peak over
#                  noise, error of the fit. Then size, axis ratio, direction and offset of three bright regions.
#   22 rings       Means, then largest values, of 17 quantities of light, colour and residual in 12 bands.
#  430 winding     Match to a bar and to spirals of nine pitches, 2 grids x 3 ranges of radius x 123.
# 1168 islands     Patches of excess, of deficit and of light on one side only, 3 maps x 2 levels x 27. The 27 are
#                  their number, their sum, eight values for each of the largest three and the share of the largest.
# 1330 companions  The number of other peaks, then 12 values for each of the strongest three.
# 1367 spiral      The winding rate of the arms in eight bands and its gain (208), what the arms add to a bar (288),
#                  the light that both leave (354) and its patches, 2 signs x 2 levels x 27.
# 2325 coherence   One pattern of 2, 3 or 4 arms in total, red and blue light (235), 4 colour maps x 72, the symmetry
#                  of 4 maps of the light that it leaves x 104, 5 products x 8 and the gain, 3 colours x 3 x 8.
# 3376 bar         Shapes of 16 layers of brightness (20), then a line through the centre, 2 grids x 3 colours x 34.
# 3600 pitch       How often arms cross rays and rings, 2 grids x 2 colours x 2 filters x 4 ranges of radius x 9.
# 3888 track       Shapes of the bright regions of the polar grid, 2 grids x 2 colours x 4 levels x 19.
# 4192 edge        Directions of the edges of the polar grid, 2 grids x 2 colours x 2 steps x 163.

WIND, SPIRALS = np.geomspace(0.1, 1.45, 48)[:, None], []
TWIST = 1 / np.tan(np.deg2rad([8, 11, 14, 18, 23, 29, 36, 45, 57]))
for lo in (0, 14, 24):
    wave = exp(1j * np.outer(arange(1, 6), np.r_[-TWIST, TWIST])[..., None] * log(WIND[lo : lo + 28, 0]))
    wave -= wave.mean(2, keepdims=True)
    SPIRALS.append((slice(lo, lo + 28), wave / sqrt((abs(wave) ** 2).mean(2, keepdims=True))))


# The ellipse with the second moments of the region above a level that holds the centre.
def ellipse(light, level, x, y):
    mask = cv.morphologyEx((light > level).astype("u1"), cv.MORPH_CLOSE, CLOSING)
    mask[round(y), round(x)] = 1
    area = cv.floodFill(mask, None, (round(x), round(y)), 2, flags=8)[0]
    m = cv.moments((mask == 2).astype("u1"), True)
    xx, yy, xy = m["mu20"] / area + 1 / 12, m["mu02"] / area + 1 / 12, 2 * (m["mu11"] / area)
    total, diff, angle = xx + yy, hypot(xx - yy, xy), arctan2(xy, xx - yy)
    r, b = sqrt(2 * (total + diff)), sqrt(max(2 * (total - diff), 0))
    return r, b / r, angle / 2, hypot(m["m10"] / area - x, m["m01"] / area - y), mask == 2


# The mean direction of the long axes, which repeats after half a turn.
def direction(*regions):
    return np.angle(sum((1 - q) * exp(2j * angle) for _, q, angle, *_ in regions)) / 2


# Harmonics 1 to 5 of a polar map against a bar and against spirals of fixed pitch.
def winding(grid):
    coeff, out = np.fft.rfft(grid)[:, 1:6].T / 96, []
    for rings, wave in SPIRALS:
        a = coeff[:, rings]
        p, n = np.split(abs((a[:, None] * wave).mean(2)), 2, 1)
        amp, b, h = abs(a).mean(1), abs(a.mean(1)), abs((p - n).sum(0))
        out += [amp, b, b / (amp + 0.01), maximum(p, n), abs(p - n), h, h / (p.sum(0) + n.sum(0) + 0.01)]
    return pack(*out)


# The connected patches of a map above two levels, and the three with the largest sum.
def patches(field, region, x, y, r, flux):
    out = []
    for level in (1.8, 3.2):
        count, labels, stats, centers = cv.connectedComponentsWithStats((region & (field > level)).astype("u1"))
        on, keep, best = labels > 0, np.flatnonzero(stats[1:, 4] >= 4) + 1, zeros((3, 8))
        mass = np.bincount(labels[on], field[on], count)
        order = keep[np.argsort(-mass[keep])]
        for slot, k in zip(best, order):
            (left, top, w, h, area), (dx, dy) = stats[k], centers[k] - (x, y)
            m = cv.moments((labels[top : top + h, left : left + w] == k).astype("u1"), True)
            diff, xy, trace, dist = m["mu20"] - m["mu02"], m["mu11"], m["mu20"] + m["mu02"] + area / 6, hypot(dx, dy)
            align = (diff * (dx**2 - dy**2) + 4 * xy * dx * dy) / (trace * (dist**2 + 1))
            slot[:4] = mass[k] / flux, area / r**2, dist / r, sqrt(trace / area) / r
            slot[4:] = hypot(diff, 2 * xy) / trace, align, area / (w * h), mass[k] / area
        total = mass[order].sum() / flux
        out += [len(order), total, best, best[0, 0] / (total + 1e-5)]
    return pack(*out)


# Each band is predicted from the other bands, once with a bar alone and once with a bar and arms.
def spiral(light, base, red, scale, coeff):
    h = coeff.T[..., None]
    gain = ((RHS @ h).conj() * (SOLVE @ h)).real.sum((-1, -2))[..., 1:]
    extra = gain - gain[:, :1]
    score = extra.sum(-1) - np.float32(0.25) * (arange(19) > 0)
    best, (a, b) = score.argmax(1), np.split(score[:, 1:], 2, 1)
    rate = np.r_[0, RATES][best]
    out = [abs(rate), abs(np.diff(rate)), maximum(a, b), abs(a - b), extra[ROWS, best], abs(rate.mean())]

    fitted = (PROJ[ROWS, [zeros(8, int), best]] @ h)[..., 0].swapaxes(2, 3).reshape(2, 48, 7)
    models = maximum(base + scale * np.fft.irfft(fitted * 96, 96).astype("f"), 0)
    error = (light - models) / scale
    a, b = clip(error, -6, 6)
    for v in (a, b, a - b):
        power = abs(np.fft.rfft(v)[:, 1:7] / 96) ** 2
        out += [sqrt(power.reshape(8, 6, 6).mean(1)), bands(v * v, maximum(v, 0))]
    for a, b in ((a, b), (a - roll(a, 48, 1), b - roll(b, 48, 1))):
        d, power = a * a - b * b, bands(a * a)
        out += [bands(d, maximum(d, 0), minimum(d, 0)), bands(d) / (power + 0.1), bands(d > 0.25, d < -0.25)]

    z = clip(error[1], -8, 8)
    mirror = roll(z, 48, 1)
    out += [bands(z, z * z, abs(z), abs(z - mirror), abs(z + mirror), z * red)]
    for v in (z, -z, z - mirror):
        excess = maximum(v - 0.75, 0)
        a = excess.reshape(8, 6, 96).mean(1)
        side = a @ exp(1j * THETA) / (a.sum(1) + 1)
        turn = side[1:] * side[:-1].conj()
        out += [a.sum(1) / 96, a.max(1), bands(v > 1.5), abs(side), turn.real, abs(turn.imag), bands(red * excess)]
        out += [abs(np.fft.rfft(a)[:, 1:7]) / 96]
    return pack(*out), models


# One pattern of equal arms with one winding rate for each band, chosen from the other bands.
def arms(coeff):
    radial, fixed = coeff[..., 0].real @ SMOOTH.T, coeff[..., 2] @ BAR_FIT.T
    steady = (radial[..., None] + 2 * (fixed[:, BAND, None] * BAR[:, None] * exp(2j * THETA)).real).astype("f")
    waves, bar = coeff[..., 2:5].transpose(0, 2, 1)[:, :, None] * WAVE, BAR * WAVE[0]
    fit, zones = waves @ ARM.T, (waves @ ZONES.reshape(24, 48).T).reshape(3, 3, 18, 8, 3)
    observed = median(abs(zones[0]), -1)
    fit[:, 0] -= fixed[:, None] * (bar @ ARM.T)
    zones[:, 0] -= fixed[:, None, :, None] * (bar @ ZONES.reshape(24, 48).T).reshape(18, 8, 3)
    unit = fit[0] / (abs(fit[0]) + 1e-7)
    proj, strength = (zones * unit.conj()[..., None]).real, minimum(abs(fit[0]), observed)
    support = maximum(median(proj, -1), 0)
    score = minimum(strength, support[0]) * sqrt((minimum(support[1], support[2]) + 0.025) / (support.max(0) + 0.025))
    m, k = divmod(score.reshape(-1, 8).argmax(0), 18)
    best, (a, b) = score[m, k, ROWS], np.split(score, 2, 1)
    on, left, right = best > 0.045, a.max(1), b.max(1)
    amp, rate = clip((fit * unit.conj()).real, 0, support)[:, m, k, ROWS] * on, RATES[k] * on
    phase = unit[m, k, ROWS][BAND, None] * WAVE[m[BAND], k[BAND], arange(48), None].conj()
    wave = (phase * exp(1j * (m[:, None] + 2) * THETA)[BAND]).real
    out = [(m + 2) * on, abs(rate), abs(np.diff(rate)), best, amp, abs(fixed), maximum(a, b).mean(2)]
    out += [maximum(a, b).max(2), abs(a - b).mean(2), proj[:, m, k, ROWS] * on[:, None]]
    out += [(left > right).mean(1) * (right > left).mean(1)]
    return pack(*out), steady, (2 * amp[:, BAND, None] * ENVELOPE[:, None] * wave).astype("f")


# Band means of stacks of polar maps, in the order of the stack.
def means(*maps):
    return np.stack([v.reshape(-1, 8, 576).mean(2) for v in maps], 1)


# The pattern, the structure of the colour, the symmetry of the light that is left and the gain.
def coherence(signal, base, scale, coeff, colors, noise):
    fit, steady, wave = arms(coeff)
    ch = np.stack([v for x in colors for v in (x[..., 0] - x[..., 2], x[..., 1] - x.mean(2))])
    ch = clip(ch / (base + 6 * noise), -2, 2)
    v = ch - ch.mean(2, keepdims=True)
    maps = means(ch, abs(v), v * v, abs(v - roll(v, 48, 2)), abs(v - roll(v, 4, 2)))
    power = abs(np.fft.rfft(v)[..., 1:5] / 96).reshape(4, 8, 6, 4).mean(2)
    out = [fit, np.c_[maps.reshape(4, 40), power.reshape(4, 32)]]

    before, after = (clip((signal - maximum(0, base + scale * v)) / scale, -6, 6) for v in (steady, steady + wave))
    (a, r, b), gain = after, before**2 - after**2
    delta = r - b
    v = np.stack((a, r, b, clip(delta, -6, 6)))
    maps = [v, v * v, maximum(v, 0), maximum(-v, 0)]
    for k in (2, 3, 4):
        copies = np.stack([roll(v, 96 * i // k, 2) for i in range(1, k)])
        miss = v - copies.mean(0)
        maps += [abs(miss), miss * miss, maximum(minimum(v, copies.min(0)), 0)]
    a, d = maximum(a, 0), a * delta
    out += [means(*maps), bands(d, r * b, abs(d), maximum(delta, 0) * a, maximum(-delta, 0) * a)]
    return pack(*out, means(gain, maximum(gain, 0), minimum(gain, 0)))


# Elongation of 16 layers of brightness, and its drop outside a bar.
def layers(red, w, q, r):
    if len(w) < 64:
        return zeros(20)
    bins, sq = np.searchsorted(-np.quantile(red, 1 - np.geomspace(0.01, 1, 17)[1:-1]), -red), w * w
    xx, xy, power, n = (np.bincount(bins, z, 16) for z in (sq.real, sq.imag, abs(w) ** 2, None))
    moment, radius, stop = (xx + 1j * xy) / (power + 1), sqrt(power / (n + 1)), arange(3, 14)
    vector, strength = (mean_over(z, stop // 3, stop + 1) for z in (moment, abs(moment)))
    stable, outside = abs(vector), (moment[stop + 1] + moment[stop + 2]) / 2
    drop, penalty = strength - abs(outside), 1 - (1 - q) * (1 - vector.real / (stable + 1e-5)) / 2
    score = stable * maximum(drop, 0) * penalty * (radius[stop] >= 4)
    k, v = score.argmax(), np.array((stable, drop, abs(vector - outside)))
    out = score[k], v[:, k], radius[stop[k]] / r, stable[k] / (strength[k] + 1e-5)
    return pack(*out, abs(moment).reshape(8, 2).mean(1), np.c_[v.mean(1), v.max(1)])


# A straight excess of light through the centre that ends at the same radius on both sides.
def line(slit, noise):
    wings, ends = np.stack([(roll(slit, d, 1) + roll(slit, -d, 1)) / 2 for d in (7, 14)]), arange(6, 22)
    h = ((slit - wings) / (maximum(0, wings) + maximum(0, slit) + 4 * noise)).mean(0)
    inner, outer = mean_over(h, ends // 3, ends), mean_over(h, ends + 1, ends + 1 + ends // 2)
    weak, fall = (minimum(v[:, :48], v[:, 48:]) for v in (inner, inner - outer))
    score = maximum(weak, 0) * maximum(fall, 0)
    k, j = divmod(score.argmax(), 48)
    tips, past, axis = inner[k, j::48], outer[k, j::48], h[:, j::48].mean(1).reshape(11, 3).mean(1)
    out = [v[k, j] for v in (score, weak, fall)] + [ends[k] / 32, abs(tips[1] - tips[0])]
    out += [past.mean(), abs(past[1] - past[0]), axis]
    return pack(*out, *(v.max(1).reshape(8, 2).mean(1) for v in (score, weak)))


# The bright regions of a polar map. Five copies of the rays let a region cross the first ray.
def arcs(x, level):
    n, labels, boxes, centers = cv.connectedComponentsWithStats(np.tile((x > level).astype("u1"), (1, 5)))
    (left, _, width, height, size), (x0, y0) = boxes.T, centers.T
    keep = (x0 >= 192) & (x0 < 288) & (left > 0) & (left + width < 480) & (size >= 9)
    loop, inside = size[1:][width[1:] == 480].sum() / labels.size, keep[labels]
    (rr, cc), group = divmod(np.flatnonzero(inside), 480), labels[inside]
    u, v = (rr - y0[group]) * TRACK_DU, (cc - x0[group]) * STEP
    du, dv, cross = (np.bincount(group, z, n)[keep] for z in (u * u, v * v, u * v))
    slope, align = abs(cross / (du + 1e-6)), cross / sqrt(du * dv + 1e-9)
    span, arc, a, y, size = height[keep] * TRACK_DU, width[keep] * STEP, x0[keep] * STEP, y0[keep], size[keep] / x.size
    radial, w = span * exp(-arc) * clip((34 - y) / 18, 0, 1), size / (size.sum() + 1e-9)
    pair = (0.5 - 0.5 * cos(a[:, None] - a)) ** 4 * exp(-abs(y[:, None] - y) / 6) * minimum(radial[:, None], radial)
    wound = abs(align) * minimum(arc, slope * span)
    out = [loop, pair.max(initial=0), radial.max(initial=0), len(size), size.sum(), size.max(initial=0)]
    out += [f for v in (span, arc, wound) for f in (v.max(initial=0), w @ v)] + [w @ abs(align), abs(w @ align)]
    return out + [w @ np.arctan(slope), w @ arctan2(span, arc), w @ y, w @ (size / (span * arc)), w @ abs(arc - span)]


def named(image, view=0):
    sky, rgb = SKY[view], cv.resize(image, (128, 128), interpolation=cv.INTER_AREA).astype("f")
    rgb -= median(rgb[sky].T, 1)
    light = cv.GaussianBlur(rgb.mean(2), (7, 7), 1.1)

    # The centre is the point near the peak about which the light is most symmetric.
    row, col = divmod(((maximum(light, 0) + 0.01) * exp(-DIST / 242)).argmax(), 128)
    (dy, dx), (v, u) = np.indices((9, 9), "f").reshape(2, 81, 1, 1) / 2 - 2, np.indices((25, 25), "f") - 12
    patch = sample(light, (col + dx + u).reshape(-1, 25), (row + dy + v).reshape(-1, 25))
    z, window = maximum(patch.reshape(81, 25, 25), 0), exp(-(u**2 + v**2) / 90)
    error, norm = (abs(z - z[:, ::-1, ::-1]) * window).sum((1, 2)), (z * window).sum((1, 2))
    best, peak = (error / (norm + 1) + 0.001 * (dx**2 + dy**2).ravel()).argmin(), max(float(light[row, col]), 1)
    x, y, noise = float(col + dx.flat[best]), float(row + dy.flat[best]), 1.4826 * median(abs(light[sky])) + 0.5

    # Size, axis ratio and direction of the galaxy, then a disk and a bulge fitted twice.
    regions = [ellipse(light, max(f * peak, 2.8 * noise), x, y) for f in (0.055, 0.16, 0.46)]
    outer, mid, inner = regions
    r, angle = float(clip(outer[0], 8, 51)), direction(outer, mid)
    q, co, si = float(clip(0.6 * outer[1] + 0.4 * mid[1], 0.14, 1)), cos(angle), sin(angle)
    qb, soft = max(q, (1 + inner[1]) / 2), 1.25 / r
    samples = sample(light, x + r * (U * co - V * q * si), y + r * (U * si + V * q * co))

    def radii(u, v):
        return (sqrt(u * u + (v / ratio) ** 2 + soft**2) - soft for ratio in (q, qb))

    med, (rd, rb) = median(samples, 1, keepdims=True), radii(U, V * q)
    scale = 2 * noise + 0.12 * maximum(med, 0)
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
        error = (samples.ravel() - a[i, j] * d[i] - c[i, j] * b[j]).reshape(48, 96)
        w = w / (1 + (error / (2 * scale)).ravel() ** 2)
    dx, dy, a, c = X - x, Y - y, a[i, j], c[i, j]
    rd, rb = radii(((dx * co + dy * si) / r).astype("f"), ((dy * co - dx * si) / r).astype("f"))
    disk, bulge = np.float32(a) * exp(-rd / DISK[i]), np.float32(c) * (1 + rb / BULGE[j]) ** -2
    model, share = disk + bulge, bulge.sum() / (disk.sum() + bulge.sum() + 1)
    out = [q, qb, r, DISK[i], BULGE[j], a / peak, c / peak, share, np.log1p(peak / noise), abs(error).mean() / peak]
    out += [v for size, ratio, phi, off, _ in regions for v in (size / r, ratio, cos(2 * (angle - phi)), off / r)]

    def polar(field, u, v, ratio=q):
        return sample(field, x + co * r * u - si * r * v * ratio, y + si * r * u + co * r * v * ratio)

    z, red = np.float32(clip((light - model) / (noise + 0.09 * model), -8, 8)), rgb[..., 0] - rgb[..., 2]
    bright, d, c = polar(np.dstack((light / peak, z, clip(red / (model + 4 * noise), -2, 2))), U, V).transpose(2, 0, 1)
    power, turned = abs(np.fft.rfft(d) / 96), roll(d, 48, 1)
    stats = [bright.mean(1), c.mean(1), c.std(1), d.mean(1), d.std(1), maximum(d, 0).mean(1), maximum(-d, 0).mean(1)]
    stats += [abs(d - turned).mean(1) / 2, abs(d + turned).mean(1) / 2, abs(d - roll(d, 3, 1)).mean(1)]
    stats += [(c * d).mean(1), sqrt((power[:, 6:17] ** 2).sum(1)), *power[:, 1:6].T]
    stats = np.stack(stats).reshape(17, 12, 4)
    out += [stats.mean(2), stats.max(2)]
    out += [winding(polar(z, WIND * cos(RAYS), WIND * sin(RAYS), ratio)) for ratio in (q, 1)]

    d, frame = hypot(dx, dy) / r, (x, y, r, r**2 * q + 1)
    turned = cv.remap(np.dstack((z, light)), 2 * x - X, 2 * y - Y, cv.INTER_NEAREST)
    out += [patches(v, (d < 1.65) & (d > 0.07), *frame) for v in (z, -z, z - turned[..., 0])]

    # Other peaks of light, and the residual on the way from each to the centre and beside that way.
    blur, found = cv.GaussianBlur(light, (0, 0), 1.6), zeros((12, 3))
    good = (blur == cv.dilate(blur, KERNEL)) & (d > max(5 / r, 0.18)) & (d < 1.75) & (z > 1)
    iy, ix = np.nonzero(good & (blur > max(3.5 * noise, 0.075 * peak)))
    if len(ix):
        order = np.argsort(-(blur[iy, ix] / (1 + d[iy, ix] ** 2)))[:3]
        at = iy[order], ix[order]
        u, v, t = (at[1] - x)[:, None], (at[0] - y)[:, None], np.linspace(0, 1, 32, dtype="f")
        link, a, b = (sample(z, x + t * u - s * v, y + t * v + s * u)[:, 7:26] for s in (0, -0.18, 0.18))
        above, tint = link - 0.5 * (a + b), (rgb[at][:, 0] - rgb[at][:, 2]) / (blur[at] + noise)
        found[:4, : len(u)] = d[at], cos(2 * (arctan2(v, u)[:, 0] - angle)), blur[at] / peak, model[at] / peak
        found[4:7, : len(u)] = z[at], turned[at][:, 1] / peak, tint
        found[7:, : len(u)] = link.min(1), link.mean(1), (link > 0.8).mean(1), above.mean(1), above.min(1)
    out += [len(ix), found.T]

    # Total, red and blue light on the grid of the arms, and the light that a bar and arms do not explain.
    wide, fine = (cv.GaussianBlur(rgb, (0, 0), s) for s in (1.1, 0.55))
    u, v = exp(LOG[:, None]) * cos(THETA), exp(LOG[:, None]) * sin(THETA)
    grid = polar(np.dstack((light, model, rgb, wide)), u, v)
    (total, base, red, _, blue), colors = grid[..., :5].transpose(2, 0, 1), (grid[..., 5:], polar(fine, u, v))
    scale, signal = 2 * noise + 0.18 * base, np.stack((total, colors[0][..., 0], colors[0][..., 2]))
    coeff = (np.fft.rfft(clip((signal - base) / scale, -3, 3))[..., :7] / 96).astype("F")
    values, models = spiral(total, base, clip((red - blue) / (scale * 3), -3, 3), scale, coeff[0])
    u, v = dx / r * co + dy / r * si, (-dx / r * si + dy / r * co) / q
    ray, ring = arctan2(v, u) * 96 / (2 * pi) % 96, (log(maximum(hypot(u, v), 0.01)) - LOG[0]) / (LOG[1] - LOG[0])
    fit = sample(models.transpose(1, 2, 0), ray, ring, cv.BORDER_WRAP)[..., 1]
    z = clip((light - fit) / (noise + 0.09 * fit), -8, 8)
    out += [values, *(patches(v, (ring >= 0) & (ring <= 47), *frame) for v in (z, -z))]
    out += [coherence(signal, base, scale, coeff, colors, noise)]

    # The last four families use two regions of their own and no model.
    outer, inner = (ellipse(light, max(f * peak, 2.5 * noise), x, y) for f in (0.055, 0.13))
    r, angle, mask = float(clip(outer[0], 9, 50)), direction(outer, inner), outer[4]
    q, c, s = float(clip((2 * outer[1] + inner[1]) / 3, 0.34, 1)), cos(angle), sin(angle)
    img, u, v = np.dstack((light, cv.GaussianBlur(rgb, (5, 5), 0.95)[..., ::2])), X[mask] - x, Y[mask] - y
    out += [layers(img[..., 1][mask], (c * u + s * v) + 1j * (c * v - s * u) / q, q, r)]
    radius = r * np.r_[arange(1, 34, dtype="f") / 32, CROSS_R, TRACK_R][:, None]
    lines, cross, track, edge = [], [], [], []
    for ratio in (q, 1):
        u, v = radius * cos(ANGLE), radius * sin(ANGLE) * ratio
        slit, annuli, table = np.split(sample(img, x + c * u - s * v, y + s * u + c * v), (33, 81))
        lines += [line(slit[..., k], noise) for k in (0, 1, 2)]
        cross += [pitch(contrast(annuli[..., k], noise)) for k in (0, 2)]
        maps = table[..., 0], table[..., 1], table[..., 2] - table[..., 1]
        total, red, tint = (contrast(v, 2 * noise) for v in maps)
        track += [arcs(v, level) for v in (total, red) for level in (0.35, 0.7, 1.4, 2.8)]
        edge += [edges(np.arcsinh(v), step) for v in (total, tint) for step in (1, 3)]
    return pack(*out, *lines, *cross, *track, *edge)
