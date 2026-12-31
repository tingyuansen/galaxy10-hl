"""The 256 features, each drawn on one barred spiral from what it reads there (fig_measurements).
features.npz holds the maps of this galaxy and the cells of the page, by family. A cell is the name of a function
below and its arguments. View 0 follows the tilt of the galaxy and view 1 is circular."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy import ndimage

plt.switch_backend("agg")
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9, "pdf.fonttype": 42})
HERE, STEP, INK, RED = Path(__file__).parent, np.pi / 48, "#1a1a1a", "#d1495b"
PHI, TURN, RING = np.arange(96) * STEP, np.linspace(0, 2 * np.pi, 121), np.arange(48)
BUTT, DASH, DOTS = dict(solid_capstyle="butt"), dict(ls=(0, (3, 2)), lw=0.6), dict(ls=(0, (2, 1.5)))
MARK, HOLLOW = dict(marker="o", ls="", mew=0), dict(marker="o", ls="", mfc="none", mec=RED, mew=0.9)
SIGNED = "RdBu_r", "RdBu", "RdYlBu_r", "PuOr_r", "PiYG", "PRGn", "BrBG_r"
COLOURS = "#8ab17d", "#3b75af", "#2a9d8f", "#c8532b", "#e9c46a", "#803566"
LETTERS = {32: "a", 48: "b", 61: "c", 60: "d"}  # the features with values in the figure of the ten classes
m = dict(np.load(HERE / "features.npz"))


class Cell:
    """A square around the galaxy. Maps are painted on 112 x 112 pixels and lines are drawn in image pixels."""

    def window(self, table="rings", view=0, lo=0, hi=None, zoom=1.3):
        """Show the rings lo to hi of a table, or the field out to zoom galaxy sizes."""
        x, y, a, q, t = m["frame_geo" if table in ("slit", "pitch", "turn") else "geo"]
        self.ax, self.geo, self.band = plt.gca(), (x, y, a, 1 if view else q, t), slice(lo, hi and hi + 1)
        self.radii, (inner, outer), self.ends = m[table + "_radii"], m[table + "_edges"], []
        self.step = np.log(self.radii[1] / self.radii[0])
        if hi:
            self.ends, zoom = [inner[lo], outer[hi]], np.clip(1.2 * outer[hi], 0.2, 1.62 if table == "turn" else 2.6)
        half, grid = float(zoom) * a, np.arange(0.5, 112) / 56 - 1
        self.box = x - half, x + half, y + half, y - half
        self.grid = gx, gy = np.meshgrid(x + half * grid, y + half * grid)
        dx, dy = gx - x, gy - y
        self.uv = u, v = (dx * np.cos(t) + dy * np.sin(t)) / a, (dy * np.cos(t) - dx * np.sin(t)) / a / self.geo[3]
        i, j = np.rint(gy).astype(int), np.rint(gx).astype(int)
        self.sky = i, j, (i >= 0) & (i < 128) & (j >= 0) & (j < 128)
        r, j = np.hypot(u, v), np.rint(np.arctan2(v, u) / STEP).astype(int) % 96
        self.ring = np.searchsorted(inner, r) - 1, j, (r > inner[lo]) & (r <= outer[hi or -1])
        grey = ndimage.map_coordinates(np.sqrt((m["light"] / m["peak"]).clip(0, 1)), [gy, gx], order=1, mode="nearest")
        self.rgb = np.where(self.sky[2], 1 - 0.27 * grey, 1)[..., None] * np.ones(3)

    def look(self, field, outside=0):
        """A map of the image or a table of rings and angles, at the pixels of the cell."""
        i, j, ok = self.sky if len(field) == 128 else self.ring
        return np.where(ok, field[i * ok, j * ok], outside)

    def paint(self, field, cmap, keep=1, top=None, low=0, floor=0.12, under=None):
        """Colour a map where keep holds, over a pale map of all that is read if under is given."""
        if under:
            self.paint(*under, 0.5)
            keep, floor, top = field != 0, 0.45, top or np.percentile(abs(field[self.band]), 99.5) + 1e-9
        top = top or np.percentile(abs(field[self.band]), 99) + 1e-9
        low, floor = (-top, 0) if cmap in SIGNED else (low, floor)
        value = floor + (1 - floor) * ((self.look(field) - low) / (top - low)).clip(0, 1)
        a = self.look(np.broadcast_to(keep, field.shape))[..., None]
        self.rgb = self.rgb * (1 - a) + plt.get_cmap(cmap)(value)[..., :3] * a

    def fill(self, mask, colour, alpha):
        self.paint(mask, ListedColormap([colour]), mask * alpha, 1)

    def outline(self, mask, lw=0.5, color=INK, **kw):
        self.ax.contour(mask.astype(float), levels=[0.5], colors=color, linewidths=lw, **kw)

    def line(self, r, phi, geo=None, color=INK, lw=0.8, **kw):
        x, y, a, q, t = geo or self.geo
        u, v = np.multiply(a, r) * np.cos(phi), np.multiply(a, r) * np.sin(phi) * q
        self.ax.plot(x + u * np.cos(t) - v * np.sin(t), y + u * np.sin(t) + v * np.cos(t), color=color, lw=lw, **kw)

    def arms(self, k, rate, phase, r, **kw):
        for j in range(k):
            self.line(r, rate * np.log(r) + (2 * np.pi * j - phase) / k, **kw)

    def finish(self):
        for r in self.ends:
            self.line(r, TURN, color="0.25", lw=0.4)
        self.ax.imshow(self.rgb.clip(0, 1), extent=self.box, interpolation="nearest", zorder=0)
        if self.sky[2].mean() < 0.95:  # the frame of the image
            corners = np.array([(0, 0), (128, 0), (128, 128), (0, 128), (0, 0)]) - 0.5
            self.ax.plot(*corners.T, color="0.5", lw=0.5, zorder=1)
        self.ax.set(xlim=self.box[:2], ylim=self.box[2:])


def harmonics(table, first, last):
    c = np.fft.rfft(table)
    c[:, :first] = c[:, last + 1 :] = 0
    return np.fft.irfft(c, 96)


def opposite(table):
    return np.roll(table, 48, 1)


def contrast(table, noise):
    med = np.median(table, 1, keepdims=True)
    return (table - med) / np.maximum(noise, 0.08 * abs(med))


def profile(c, q, level):
    (x, y, radius, _, angle), (a, b, t, dx, dy), (bulge, disk, core) = m["geo"], m["ellipses"][level], m["fit"]
    near, light, stretch = max(1.45 * a / radius, 0.5), m["light"] / m["peak"] * 30, 1.5 * a / radius
    c.window("rings", q == "bulge", zoom=dict(bulge=0.36, bulge_ratio=stretch, size=near, offset=near).get(q, 1.3))
    c.ring = *c.ring[:2], c.ring[2] & c.sky[2]
    shown = dict(peak=m["light"] / m["noise"] / 3, disk=m["disk"] / m["peak"] * 30).get(q, light)
    shown = abs(m["fit_error"]) if q == "error" else np.arcsinh(shown)
    low, top = np.nanpercentile(c.look(shown, np.nan), (2, 99.5))
    c.paint(shown, "YlOrBr" if q == "error" else "Greys", 1, top, low, 0)
    if q in ("radius", "size", "ratio", "offset", "bulge_ratio"):
        c.outline(m["isophotes"][level], color="0.2" if q == "bulge_ratio" else INK)
    if q == "bulge":
        (u, v), blur = c.uv, 1.25 / radius
        shape = (1 + (np.sqrt(u * u + (v / bulge) ** 2 + blur**2) - blur) / core) ** -2
        c.ax.contourf(*c.grid, shape, levels=[0.03, 0.12, 0.4, 1.01], colors=["#f6d2a9", "#f19c7c", RED], alpha=0.8)
        c.ax.contour(*c.grid, shape, levels=[0.03, 0.12, 0.4], colors=INK, linewidths=0.35)
    here, there, dot, arrow = (x, y, a, b, t), (x + dx, y + dy, a, b, t), (0, 0), dict(color=RED, lw=1.3, **BUTT)
    oval, lw = ((x, y, a, bulge, angle), 1) if q == "bulge_ratio" else (there, 0.9)
    axes = [(1, TURN, dict(geo=oval, color=RED, lw=lw))]
    axes += [([-1, 1], phi, dict(geo=oval, color=RED, lw=0.7)) for phi in PHI[[0, 24]]]
    rim, top = (63.5, 63.5, 54, 1, 0), (*m["peak_at"], 1, 1, 0)
    for r, phi, style in dict(
        peak=[(1, TURN, dict(geo=rim, **DASH)), (*dot, dict(geo=top, ms=5, **HOLLOW))],
        error=[(1, TURN, dict(DASH, lw=0.5))], disk=[(disk, TURN, dict(color=RED, lw=1)), (1, TURN, DASH)], bulge=[],
        radius=[([0, 1], 0, arrow), (*dot, dict(color=RED, marker="o", ms=1.8))], ratio=axes, bulge_ratio=axes,
        size=[(1, TURN, dict(geo=here, color=RED, lw=0.9)), ([0, 1], 0, dict(geo=there, **arrow)), (1, TURN, DASH)],
        offset=[(*dot, dict(marker="+", ms=6, mew=0.7)), (*dot, dict(geo=there, ms=3.5, **HOLLOW))],
    )[q]:
        c.line(r, phi, **style)


def rings(c, q, band, largest, first=1, last=1):
    c.window("rings", 0, 4 * band, 4 * band + 3)
    light, d, colour = m["rings"].transpose(2, 0, 1)
    field, cmap = dict(
        mean_light=(light, "Greys"), mean_residual=(d, "RdBu_r"), positive_residual=(d.clip(0), "Reds"),
        mean_colour=(colour - np.median(colour[:38]), "RdYlBu_r"), even_residual=((d + opposite(d)) / 2, "RdBu_r"),
        colour_scatter=(colour - colour.mean(1, keepdims=True), "RdYlBu_r"),
        colour_residual_product=(colour * d, "PuOr_r"),
        angular_roughness=(abs(d - np.roll(d, 3, 1)), "Purples"), harmonics=(harmonics(d, first, last), "RdBu_r"),
    )[q]
    strength = field.mean(1) if q[:4] == "mean" else field.std(1)
    pale = largest * (strength < strength[c.band].max())  # only the strongest ring counts
    under = (d, "RdBu_r") if q == "positive_residual" else None
    c.paint(field, cmap, np.where(pale, 0.25, 1)[:, None], low=0 if under else field[c.band].min(), under=under)


def regions(c, q, source, side, level, rank=1):
    c.window()
    z, zone, cmap = m[source], m[source + "_zone"], "RdBu" if side == "deficit" else "RdBu_r"
    field = dict(excess=z, deficit=-z).get(side, z - m["opposite"])
    labels, n = ndimage.label(zone & (field > level), np.ones((3, 3)))
    found = sorted((k for k in range(1, n + 1) if (labels == k).sum() > 3), key=lambda k: -field[labels == k].sum())
    kept, one, top = np.isin(labels, found), labels == found[rank - 1], np.percentile(abs(field[zone]), 98)
    part, lw = dict(count=(kept, 0.5), total=(kept, 0.4), area=(kept, 0.35)).get(q, (one, 0.6))
    c.paint(field, cmap, zone * (0.45 if q in ("mass", "total") else 1), top)
    c.outline(part, lw)
    if q in ("mass", "total"):
        c.paint(field, cmap, part, top)
    elif q == "area":
        c.fill(one, INK, 0.85)
    elif q == "count":
        c.ax.plot(*np.transpose(ndimage.center_of_mass(kept, labels, found))[::-1], color=INK, ms=1.6, **MARK)
    elif q == "size":  # a circle with the root mean square extent of the region
        ys, xs = np.nonzero(one)
        c.line([0], 0, (xs.mean(), ys.mean(), 1, 1, 0), ms=1.5, **MARK)
        c.line(1, TURN[::2], (xs.mean(), ys.mean(), np.sqrt(xs.var() + ys.var() + 1 / 6), 1, 0))


def companions(c, q):
    c.window()
    (x, y), (px, py), peak = m["geo"][:2], m["companion"], m["peak"]
    shown = m["disk"] + m["bulge"] if q == "model" else m["light"]
    c.paint(np.arcsinh(shown / peak * 30), "Greys", 1, np.arcsinh(30), 0, 0)
    if q == "model":
        c.ax.contour(m["blurred"], levels=np.array([0.04, 0.075, 0.15, 0.3]) * peak, colors=RED, linewidths=0.4)
    else:
        c.ax.plot([px, 2 * x - px], [py, 2 * y - py], color=INK, lw=0.5, ls=":")
        c.ax.plot(2 * x - px, 2 * y - py, "s", mfc="none", mec=RED, ms=5.5, mew=0.9)
    c.ax.plot(px, py, "o", mfc="none", mec=INK, ms=6, mew=0.8)


def layers(c, q, n=0):
    """Sixteen brightness layers. The layers n // 3 to n keep the direction of the bar and the next two lose it."""
    c.window("turn", zoom=0.62 if q == "score" else 1.08)
    layer, moment, radius = m["layer"], m["layer_moment"], m["layer_radius"] / c.geo[2]
    c.paint((15 - layer) / 15, "YlGnBu", layer >= 0, 1.15, -0.15, 0)
    if q == "direction":
        for r in (radius, -radius):
            c.line(r, np.unwrap(np.angle(moment)) / 2, color=RED, lw=0.7, marker="o", ms=1.6, mew=0)
        return
    c.outline((layer >= n // 3) & (layer <= n), 0.6)
    c.outline((layer >= 0) & (layer <= n + 2), 0.4, linestyles="dashed")
    for a, b, style in ((n // 3, n, dict(lw=1.3)), (n + 1, n + 2, dict(lw=0.9, **DOTS))):
        c.line([-radius[b], radius[b]], np.angle(moment[a : b + 1].mean()) / 2, color=RED, **style)


def bar(c, q, view, colour, n=21):
    """Light of each ray over the rays 26 and 52 degrees to its sides, and the best bars of half-length n and n + 1."""
    c.window("slit", view, zoom=np.clip(1.3 * (n + 2.5 + (n + 1) // 2) / 32, 0.5, 1.2))
    slit, h = m["slit"][view, ..., colour].astype(float), 0
    for d in (7, 14):
        wings = (np.roll(slit, d, 1) + np.roll(slit, -d, 1)) / 2
        h = h + (slit - wings) / (wings.clip(0) + slit.clip(0) + 4 * m["noise"]) / 2

    def trial(n):
        inner, outer = h[n // 3 : n].mean(0), h[n + 1 : n + 1 + n // 2].mean(0)
        both, fall = (np.minimum(v[:48], v[48:]) for v in (inner, inner - outer))
        return both if q == "excess" else both.clip(0) * fall.clip(0)

    c.paint(h, "RdBu_r", 1, 0.3)
    for n in [max(range(6, 22), key=lambda n: trial(n).max())] if q == "profile" else (n, n + 1):
        ends = n // 3 + 0.5, n + 0.5, n + 1.5, n + 1.5 + n // 2
        lines = [(ends[:2], dict(lw=1.3, **BUTT)), (ends[2:], dict(ls=(0, (1.2, 1))))][: 1 + (q == "score")]
        if q == "profile":
            lines = [((0.5, 33.5), dict(lw=0.4)), ((3.5, 6.5), dict(lw=2, **BUTT))]
        for phi in PHI[trial(n).argmax() + np.array([0, 48])]:
            for r, style in lines:  # for a score the light must also drop past both tips
                c.line(np.divide(r, 32), phi, **style)


def crossings(x, closed):
    """Places where the sign differs from that of the last sample with |x| > 1, along a ring (closed) or a ray."""
    hit = np.flatnonzero(abs(x) > 1)
    return hit[(x[hit] > 0) != np.roll(x[hit] > 0, 1)] if closed else hit[1:][np.diff(x[hit] > 0)]


def pitch(c, q, view, colour, sharp, lo, hi):
    c.window("pitch", view, lo, hi)
    b, n, r = contrast(m["pitch"][view, ..., colour].astype(float), m["noise"]), (hi - lo + 1) // 6, c.radii
    b = (b + np.roll(b, 1, 1) + np.roll(b, -1, 1)) / 3
    b = b - sharp * (np.roll(b, 10, 1) + np.roll(b, -10, 1)) / 2
    around, rays = [crossings(x, True) for x in b], [lo + crossings(x, False) for x in b[c.band].T]
    z = np.arcsinh(b)
    dr, da = abs(np.diff(z, axis=0, append=z[-1:])) / c.step, abs(z - np.roll(z, 1, 1)) / STEP
    dr[hi] = 0
    if q in ("radial_variation", "angular_variation"):
        field, cmap = (dr, "GnBu") if q[0] == "r" else (da, "YlOrRd")
        c.paint(field, cmap, 1, np.percentile(field[c.band], 98), floor=0.08)
    elif q == "variation_pitch":  # brown for a change along the ring, green for a change along the ray
        c.paint((da - dr) / (da + dr + 0.5), "BrBG_r", 1, 1)
    else:
        c.paint(b, "RdBu_r", 1, 6)
    rule = dict(lw=0.45, color="0.35", ls=(0, (1.2, 1.2))), dict(lw=0.7)
    if q in ("angular_rate", "rate_pitch"):
        for i in (lo + n, lo + 3 * n, hi - n)[:: 2 if q == "rate_pitch" else 1]:
            c.line(r[i], TURN, lw=0.5)
            c.line(r[i], PHI[around[i]], ms=1.7, **MARK)
    elif q == "rings_with_4":
        for i in range(lo + 2, hi + 1, n):
            c.line(r[i], TURN, **rule[len(around[i]) > 3])
    every = dict(radial_rate=12, rate_pitch=24, rays_with_2=6, ray_scatter=6).get(q)
    for j in range(0, 96, every) if every else ():
        if every > 6:
            c.line(c.ends, PHI[j], lw=0.5)
            c.line(r[rays[j]], PHI[j], ms=1.7, **MARK)
        elif q == "rays_with_2":
            c.line(c.ends, PHI[j], **rule[len(rays[j]) > 1])
        else:  # thicker rays cross more arms
            c.line(c.ends, PHI[j], lw=0.3 + 0.4 * len(rays[j]), **BUTT)


def winding(c, q, view, lo, hi, k, angle=45):
    """The harmonics 1 to 5 of the residual and their match to logarithmic spirals of one pitch and both senses."""
    c.window("winding", view, lo, hi)
    table, logr = m["winding"][view].astype(float), np.log(c.radii[c.band].astype(float))
    a, rate, summed = np.fft.rfft(table)[c.band, 1:6].T / 96, 1 / np.tan(np.deg2rad(angle)), q in ("net", "balance")
    wave = {s: np.exp(1j * s * rate * np.outer(range(1, 6), logr)) for s in (-1, 1)}
    wave = {s: (w - w.mean(1, keepdims=True)) / w.std(1, keepdims=True) for s, w in wave.items()}
    fit, still = {s: (a * w).mean(1) for s, w in wave.items()}, a[k - 1].mean()
    strong = max(fit, key=lambda s: abs(fit[s] if summed else fit[s][k - 1]).sum())
    field = harmonics(table, 1, 5) if summed else harmonics(table, k, k)
    if q == "stationary":  # one phase at all radii, as in a bar
        field = np.tile(2 * np.real(still * np.exp(1j * k * PHI)), (48, 1))
    elif q == "fraction":
        c.arms(k, 0, np.angle(still), c.ends)
    elif q == "balance":  # the light that the spirals of both senses match
        part = np.zeros((48, 49), complex)
        part[c.band, 1:6] = 96 * sum(fit[s][:, None] * wave[s].conj() for s in fit).T
        field = np.fft.irfft(part, 96)
    c.paint(field, "RdBu_r")
    if q in ("match", "difference", "net", "balance"):
        for s, style in ((strong, dict(lw=0.9)), (-strong, dict(lw=0.7, **DOTS)))[: 1 if q == "match" else 2]:
            c.arms(k, s * rate, np.angle(fit[s][k - 1]), np.exp(np.linspace(logr[0], logr[-1], 60)), **style)


def arm_fit(c, q):
    """One harmonic with the pattern that is fitted to the rings outside one band (dashed)."""
    lo, zoom = dict(bar=(12, 1), zone=(12, 1.45), gain=(36, 1.2 * m["model_edges"][1, 41]))[q]
    c.window("model", zoom=zoom)
    table, amp, r = m["light_contrast"].clip(-3, 3), m["bar_amplitude"], c.radii.astype(float)
    bars = 2 * np.real(amp[:, None, None] * m["bar_shape"][:, None] * np.exp(2j * PHI))  # in total and red light
    if q == "bar":
        c.paint(bars[1], "RdBu_r", 1, 2 * abs(amp[1]))
        c.line([-0.9, 0.9], -np.angle(amp[1]) / 2, lw=0.9)
    elif q == "zone":  # read on the outer 16 rings
        field = harmonics(table, 2, 2) - bars[0]
        top = np.percentile(abs(field[(RING > 31) & (r < 1.3)]), 99)
        c.paint(field, "RdBu_r", np.where(RING < 32, 0.4, 1)[:, None], top)
        for first, lw in ((0, 0.5), (32, 1.1)):
            c.arms(2, m["arm_rate"], m["arm_phase"], r[first:], lw=lw)
        c.line(m["model_edges"][0, 32], TURN, color="0.25", lw=0.4)
    else:
        out, rate, field = (RING < lo - 1) | (RING > lo + 6), m["gain_rate"], harmonics(table, 3, 3)
        shown = c.look(np.where(out[:, None], field, np.nan), np.nan)
        c.paint(field, "RdBu_r", out[:, None], np.nanpercentile(abs(shown), 98) + 1e-9)
        phase = np.angle((np.fft.rfft(table)[:, 3] * np.exp(3j * rate * np.log(r)))[out & (r < 1.3)].sum())
        for part in (RING < lo - 1, (RING > lo + 6) & (r < 1.75)):
            c.arms(3, rate, phase, r[part])
    for e in m["model_edges"][[0, 1], [lo, lo + 5]]:
        c.line(e, TURN, lw=0.6, **DOTS)


def arms(c, q, band, signal, k=1):
    """The residual before and after the arms are fitted. Signal 1 of an error is the part that is not symmetric."""
    c.window("model", 0, 6 * band, 6 * band + 5)
    before, after = (m[s].clip(-6, 6) for s in ("before", "after"))
    waves = [harmonics(v, k, k) for v in (before, after, before - after)]
    drop = (before - signal * opposite(before)) ** 2 - (after - signal * opposite(after)) ** 2
    field, cmap, top = dict(
        rms=(waves[signal], "RdBu_r", max(abs(v[c.band]).max() for v in waves[:2])),
        drop=(drop.clip(0), "Greens", None), improved=((drop > 0.25) * 1, "PRGn", 1),
        damaged=((drop < -0.25) * -1, "PRGn", 1),
    )[q]
    c.paint(field, cmap, top=top, under=None if q == "rms" else (drop, "PRGn"))


def remaining(c, q, band, side="excess", k=1):
    """The residual after the arms, and its part of one sign above 0.75."""
    c.window("model", 0, 6 * band, 6 * band + 5)
    z = m["after"].clip(-8, 8)
    odd, even = z - opposite(z), z + opposite(z)
    whole = dict(mean=(z, "RdBu_r"), abs=(abs(z), "Greys"), odd=(odd / 2, "RdBu_r"), even=(even / 2, "RdBu_r"))
    if q in whole:
        return c.paint(*whole[q])
    z, cmap = dict(excess=(z, "Reds"), deficit=(-z, "Blues"), lopsided=(odd, "Purples"))[side]
    more = (z - 0.75).clip(0)
    around = more[c.band].mean(0)
    field, cmap = dict(
        strong=(np.where(z > 1.5, 1, 0.2 * (z > 0.75)), cmap), colour=(m["red"] * more, "PuOr_r"),
        harmonic=(np.tile(harmonics(around[None], k, k), (48, 1)), "RdBu_r"),
    ).get(q, (more, cmap))
    c.paint(field, cmap, top=1 if q == "strong" else None, under=(z, "RdBu" if side == "deficit" else "RdBu_r"))
    if q == "lopsided" and around.any():
        tip, phi = np.sqrt(np.prod(c.ends)), np.angle(around @ np.exp(1j * PHI))
        c.line([0, tip], phi, lw=1)
        c.line(tip, phi, ms=2.6, **MARK)


def colour(c, q, band, sharp, green):
    c.window("model", 0, 6 * band, 6 * band + 5)
    v = m["colour"][sharp, green].astype(float)
    d = v - v.mean(1, keepdims=True)
    if q in ("mean", "variance"):
        c.paint(v - np.median(v[:36]) if q == "mean" else d, "PiYG" if green else "RdYlBu_r")
    else:  # the opposite side, or 15 degrees along the ring
        c.paint(abs(d - np.roll(d, 48 if q == "opposite" else 4, 1)), "YlGn" if green else "YlOrRd")


def symmetry(c, q, band, signal, fold=2):
    """The residual after the disc, bulge, bar and arms, against its copies turned by 1 / fold of a circle."""
    c.window("model", 0, 6 * band, 6 * band + 5)
    total, red, blue = m["arms_after"].clip(-6, 6)
    shades = dict(total=(total, "Greys"), red=(red, "Reds"), blue=(blue, "Blues"), difference=(red - blue, "Oranges"))
    v, tint = shades[signal]
    copies = np.stack([np.roll(v, 96 * j // fold, 1) for j in range(1, fold)])
    field, cmap = dict(
        mean=(v, "RdYlBu_r"), mismatch=(abs(v - copies.mean(0)), tint), square=((v - copies.mean(0)) ** 2, tint),
        shared=(np.minimum(v, copies.min(0)).clip(0), tint), negative=((-v).clip(0), "Blues"),
        blue_excess=((blue - red).clip(0) * total.clip(0), "Blues"),
    )[q]
    c.paint(field, cmap, under=(v, "RdBu_r") if q in ("shared", "negative", "blue_excess") else None)


def track(c, q, view, colour, level):
    """Bright regions of the table of rings and angles, on five turns so that none is cut."""
    c.window("turn", view)
    bright, du, found = contrast(m["turn"][view, ..., colour].astype(float), 2 * m["noise"]) > level, c.step, []
    labels, n = ndimage.label(np.tile(bright, (1, 5)), np.ones((3, 3)))
    table = np.zeros(bright.shape, int)
    for k in range(1, n + 1):
        i, j = np.nonzero(labels == k)
        if 192 <= j.mean() < 288 and j.min() > 0 and j.max() < 479 and len(i) > 8:
            u, v = (i - i.mean()) * du, (j - j.mean()) * STEP
            box, uu, uv, vv = (i.min() - 0.5, i.max() + 0.5, j.min() - 0.5, j.max() + 0.5), u @ u, u @ v, v @ v
            found.append((len(i), i.mean(), j.mean() * STEP, *box, uv / (uu + 1e-6), uv / np.sqrt(uu * vv + 1e-9)))
            table[i, j % 96] = len(found)
    size, row, angle, top, bottom, left, right, slope, trend = np.transpose(found)
    span, arc, r = (bottom - top) * du, (right - left) * STEP, c.radii[0] * np.exp(row * du)
    radial, wind = span * np.exp(-arc) * ((34 - row) / 18).clip(0, 1), abs(trend) * np.minimum(arc, abs(slope) * span)
    near = (0.5 - 0.5 * np.cos(angle[:, None] - angle)) ** 4 * np.exp(-abs(row[:, None] - row) / 6)
    a, b = pair = np.unravel_index((near * np.minimum(radial[:, None], radial)).argmax(), near.shape)
    chosen = dict(largest=[size.argmax()], radial=[radial.argmax()], pair=pair).get(q, [])
    c.fill(table > 0, "#b5541c" if q == "area" else "#f2b98c", 0.9)
    c.fill(np.isin(table, np.add(chosen, 1)), "#b5541c", 0.95)
    if q == "count":
        c.paint((table - 1) % 10, "tab10", 0.95 * (table > 0), 9, floor=0)
    elif q == "pair":
        c.line(r[[a, b]], angle[[a, b]], ms=2.2, **MARK)
        c.line([r[a], 0, r[b]], [angle[a], 0, angle[b]], lw=0.7, **DOTS)
    elif q == "radius":
        c.line(c.radii[0] * np.exp(size @ row / size.sum() * du), TURN, lw=0.9)
        c.line(r, angle, ms=1.8, **MARK)
    for k in chosen if q == "radial" else range(len(size)):
        ends, turn = c.radii[0] * np.exp(np.array([top[k], bottom[k]]) * du), np.linspace(left[k], right[k], 30) * STEP
        if q in ("span", "difference", "radial"):
            c.line(ends, angle[k], lw=1.1 if q == "radial" else 0.8, **BUTT)
        if q in ("arc", "difference"):
            c.line(r[k], np.linspace(left[k], right[k], 40) * STEP, **BUTT)
        if q == "fill":  # the box around the region, in rings and angles
            c.line(np.r_[np.repeat(ends, 30), ends[0]], np.r_[turn, turn[::-1], turn[0]], lw=0.55, **BUTT)
        if q == "aspect":  # the diagonal of that box
            c.line(np.geomspace(*ends, 30), turn, **BUTT)
        if q in ("tilt", "strength", "winding") and wind[k] > 0:  # the line of angle against log radius
            t = np.linspace(-1, 1, 30) * (wind[k] / abs(slope[k]) if q == "winding" else span[k]) / 2
            lw = dict(tilt=0.8, strength=0.3 + 1.3 * abs(trend[k]), winding=1)[q]
            c.line(r[k] * np.exp(t), angle[k] + slope[k] * t, lw=lw, **BUTT)


def edge(c, q, view, colour, s, first, last, k=None):
    """Slopes of the light over s rings and s angles. Grey for all edges and colour for those that count."""
    lo, hi = max(8 * first, s), min(8 * last + 7, 47 - s)
    c.window("turn", view, lo, hi)
    total, red, blue = m["turn"][view].astype(float).transpose(2, 0, 1)
    z, (dr, da) = np.arcsinh(contrast(blue - red if colour else total, 2 * m["noise"])), np.zeros((2, 48, 96))
    dr[s:-s] = (z[2 * s :] - z[: -2 * s]) / (2 * s * c.step)
    da[s:-s] = (np.roll(z, -s, 1) - np.roll(z, s, 1))[s:-s] / (2 * s * STEP)
    energy, sense, pick = np.hypot(dr, da), np.sign(-da * dr), np.zeros(z.shape, bool)
    pick[c.band] = k is None or np.minimum(np.arctan2(abs(da), abs(dr)) * 16 // np.pi, 7)[c.band] == k
    paired = np.minimum(energy, opposite(energy)) * (sense * opposite(sense) > 0)
    field, cmap = dict(energy=(energy, "YlOrRd"), paired=(paired, "RdPu")).get(q, (energy * sense, "PRGn"))
    field, top = field * pick, np.percentile(abs(field[pick]), 95) + 1e-9
    c.paint(energy, "Greys", 1, 1.6 * np.percentile(energy[c.band], 99), floor=0.06)
    if cmap == "PRGn":
        c.paint(np.sign(field) * (0.3 + 0.7 * (abs(field) / top).clip(0, 1)), cmap, field != 0, 1)
    else:
        c.paint(field, cmap, field > 0, top, floor=0.4)
    if q == "change":
        c.line(m["turn_edges"][0, 8 * last], TURN, lw=0.9)
    if k is None:
        return
    angle = np.deg2rad(11.25 * (k + 0.5))  # strokes with this pitch in both senses
    for a, b in ((8, 15), (24, 31), (32, 39)) if last - first == 5 else ((lo, hi),):
        near, far = m["turn_edges"][[0, 1], [a, b]]
        t = np.linspace(-1, 1, 12) * min(0.42 * np.log(far / near) / np.sin(angle), 0.26 / np.cos(angle))
        for j in range(8):
            turn, color = ((1, "#1b7837"), (-1, "#762a83"))[j % 2]
            phi, color = j * np.pi / 4 + turn * t * np.cos(angle), color if cmap == "PRGn" else INK
            c.line(np.sqrt(near * far) * np.exp(t * np.sin(angle)), phi, color=color, lw=0.75)


def page(side=7.1 / 16):
    cells = json.loads(str(m["cells"]))
    starts = np.cumsum([0, *map(len, cells.values())])[:-1]
    heads = {n // 16 for n in starts}  # each row in which a family starts has a line of text
    size = 7.1, 16 * side + 0.2 * len(heads) + 0.02
    bottom = [size[1] - 0.01 - (row + 1) * side - 0.2 * sum(h <= row for h in heads) for row in range(16)]
    fig = plt.figure(figsize=size)

    def patch(x, y, w, color, zorder):
        corner, shape = np.divide((x, y), size), np.divide((w, side), size)
        fig.add_artist(plt.Rectangle(corner, *shape, fc=color, ec="none", zorder=zorder))

    for start, color, (name, items) in zip(starts, COLOURS, cells.items()):
        x, y = start % 16 * side, bottom[start // 16]
        fig.text(*np.divide((x + 0.03, y + side + 0.055), size), name, color="#111111", va="bottom")
        if x:
            patch(x - 0.012, y, 0.012, "white", -1)
        for n, (kind, *args) in enumerate(items, start):
            x, y = n % 16 * side, bottom[n // 16]
            patch(x, y, side, color, -2)
            ax = fig.add_axes([*np.divide((x + 0.02, y + 0.02), size), *np.divide(side - 0.04, size)])
            ax.axis("off")
            c = Cell()
            globals()[kind](c, *args)
            c.finish()
            if n in LETTERS:
                box = dict(boxstyle="square,pad=0.15", fc="white", ec="black", lw=0.6)
                ax.text(0.05, 0.95, LETTERS[n], transform=ax.transAxes, va="top", size=7, weight="bold", bbox=box)
    fig.savefig(HERE / "fig_measurements.pdf")


page()
