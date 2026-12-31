"""Seven figures of the paper, from tables/*.csv and from maps.npz, which holds the maps of 17 galaxies.
Galaxy 0 is that of the schematic, 1 to 10 are one of each class and 11 to 16 are those of the gallery."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.ticker import NullFormatter

plt.switch_backend("agg")
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif", "font.size": 9,
    "axes.labelsize": 9.5, "axes.titlesize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.size": 4,
    "ytick.major.size": 4, "xtick.minor.size": 2.2, "ytick.minor.size": 2.2, "axes.linewidth": 0.8, "axes.titlepad": 3,
    "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42,
})
HERE, W = Path(__file__).resolve().parent, 7.1  # width of the page in inches
RULE, DEEP, GREY = "#c8532b", "#6e2a12", "#4d4d4d"  # this work, its larger versions, text
EVO, AION = ("#a9c4e2", "#6b9bd1", "#3b75af"), ("#8fd0c6", "#2a9d8f", "#16645b")  # small to large networks
NOTE, HEAD = dict(color=GREY, style="italic", va="bottom"), dict(weight="bold", size=9.5, va="bottom")
ROUND, DASH = dict(solid_capstyle="round", solid_joinstyle="round"), (0, (4, 1.2))
MAPS = dict(image="image", isophotes="isophotes", flat="profile removed", turn="half-turn residual", ridge="ridges")
NAMES = ("Disturbed", "Merging", "Round", "In-\nbetween", "Cigar-\nshaped", "Barred\nspiral", "Tight\nspiral",
         "Loose\nspiral", "Edge-on,\nno bulge", "Edge-on,\nbulge")
CLASSES = [name.replace("-\n", "-").replace("\n", " ") for name in NAMES]
# Each question has its yes side first. The numbers are classes.
TREE = ("disturbed?", ("merger?", 1, 0), ("smooth?", ("cigar?", 4, ("round?", 2, 3)),
        ("edge-on?", ("bulge?", 9, 8), ("bar?", 5, ("tight?", 6, 7)))))
QUESTIONS = dict(disturbance="disturbed?", merger="merger?", smooth="smooth?", cigar="cigar-shaped?", round="round?",
                 edge="edge-on?", bulge="bulge?", bar="bar?", tight="tight arms?")
SCORES = (("top1", "top-1 accuracy [%]", 100), ("top2", "top-2 accuracy [%]", 100),
          ("cross_entropy", "cross-entropy", 1))
LINES = dict(classifier=("this work", RULE, "-o"), full_design=("this work, full design", DEEP, "-o"),
             features_alone=("this work, features alone", RULE, "-o"))
LINES |= {f"gz_evo_{k.lower()}": (f"GZ Evo {k}", c, "--s") for k, c in zip(("Nano", "Base", "Large"), EVO)}
LINES |= {f"aion_{k.lower()}": (f"AION-1 {k}", c, ":^") for k, c in zip(("Base", "Large", "XL"), AION)}

d = dict(np.load(HERE / "maps.npz"))
test, questions, sizes = (np.genfromtxt(HERE.parent / f"tables/{name}.csv", delimiter=",", names=True, dtype=None,
                                        encoding="utf-8") for name in ("test", "test_questions", "sizes"))


def pick(table, **want):
    return table[np.all([table[k] == v for k, v in want.items()], 0)]


def box(fig, x, y, w, h):  # inches from the lower left corner
    return fig.add_axes(np.divide([x, y, w, h], [*fig.get_size_inches()] * 2))


def write(fig, x, y, text, **style):
    fig.text(*np.divide((x, y), fig.get_size_inches()), text, **style)


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)


def legend(fig, handles, ncol, gap, length=2.1, pad=0.5, x=0.5):
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(x, 1), ncol=ncol, columnspacing=gap,
               handlelength=length, handletextpad=pad, borderaxespad=0.2)


def show(ax, i, kind):
    """The image of galaxy i or one of its maps, on a square around the fitted centre."""
    x, y, a, q, t = d["geometry"][i]
    half = float(np.clip(2.3 * a, 22, 64))

    def cut(field, scale=1):
        centre = (float(np.clip(v, half, 128 - half)) for v in (y, x))
        return field[tuple(slice(round(scale * (v - half)), round(scale * (v + half))) for v in centre)]

    signed = dict(cmap=plt.get_cmap("RdBu_r").with_extremes(bad="#eeeeee"))
    if kind == "image":
        ax.imshow(cut(d["image"][i], 2))
    elif kind == "isophotes":
        light = cut(d["light"][i])
        ax.imshow(np.arcsinh(light.clip(0) / 0.08), cmap="gray_r")
        ax.contour(light, levels=np.unique(d["levels"][i]), colors=RULE, linewidths=0.7)
    elif kind == "flat":  # out to 1.15 times the fitted semi-major axis
        dy, dx = np.mgrid[:128, :128] - np.array([y, x])[:, None, None]
        r = np.hypot(dx * np.cos(t) + dy * np.sin(t), (dy * np.cos(t) - dx * np.sin(t)) / q)
        ax.imshow(cut(np.where(r <= 1.15 * a, d["flat"][i], np.nan)), vmin=-0.7, vmax=0.7, **signed)
    elif kind == "turn":
        ax.imshow(cut(d["turn"][i]), vmin=-0.22, vmax=0.22, **signed)
    else:
        ridge = d["ridge"][i][np.geomspace(0.1, 1.6, 60) <= 1.15]
        ax.imshow(ridge, vmin=-0.55, vmax=0.55, aspect="auto", origin="lower", **signed)
    ax.set(xticks=[], yticks=[])


def schematic():
    """One galaxy through the three layers of the classifier."""
    fig, p, v = plt.figure(figsize=(W, 4.52)), d["scores"], d["sums"]

    def flow(*corners):
        xy = [np.divide(c, (W, 4.52)) for c in corners]
        fig.add_artist(plt.Line2D(*np.transpose(xy[:-1]), color=GREY, lw=1.3, **ROUND))
        fig.add_artist(FancyArrowPatch(*xy[-2:], transform=fig.transFigure, arrowstyle="-|>", mutation_scale=12,
                                       color=GREY, lw=1.3, shrinkA=0, shrinkB=0))

    for x, (kind, title) in zip((0.06, *np.linspace(1.56, 5.98, 4)), MAPS.items()):
        ax = box(fig, x, 4.02 - 1.06, 1.06, 1.06)
        show(ax, 0, kind)
        ax.set_title(title)
    write(fig, 0.06, 4.33, "Input", **HEAD)
    write(fig, 1.56, 4.33, "Layer 1 measures the image", **HEAD)
    write(fig, 7.04, 4.33, "no votes or labels used", ha="right", **NOTE)
    flow((1.19, 3.49), (1.49, 3.49))
    flow((6.51, 2.91), (6.51, 2.72), (0.62, 2.72), (0.62, 2.55))
    write(fig, 3.565, 2.76, "GP regression, fitted to the votes on 226,515 other galaxies", ha="center", **NOTE)

    # The share of yes in six of the nine questions, from the 16 predicted sums. The dots stand for the others.
    yes, no = v[[4, 8, 10, 12, 14]], v[[3, 9, 11, 13, 15]]
    ax, y = box(fig, 1.02, 0.46, 0.74, 1.48), np.arange(6)[::-1]
    ax.barh(y, 1, height=0.5, color="#ececec")
    ax.barh(y, [*yes / (yes + no), v[1:3].sum() / v[:3].sum()], height=0.5, color=GREY)
    ax.text(0.5, -0.95, r"$\vdots$", ha="center", va="center", size=11, color=GREY)
    ax.set(xlim=(0, 1), ylim=(-1.5, 5.5))
    ax.set_xticks([0, 1], ["0", "1"])
    ax.set_yticks(y, ["featured", "edge-on", "bulge", "bar", "tight arms", "disturbed"])
    ax.set_xlabel("share of votes", labelpad=1)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    write(fig, 0.06, 2.34, "Layer 2 predicts the votes", **HEAD)
    flow((1.84, 1.0896), (2.10, 1.0896))

    ax = box(fig, 2.16, 0.06, 4.9, 1.98)
    ax.axis("off")
    ax.set(xlim=(0, 4.9), ylim=(-0.6, 9.6))
    write(fig, 2.20, 2.34, "Layer 3 follows the tree", **HEAD)
    write(fig, 7.02, 2.34, "answers fitted to $N$ labelled galaxies", ha="right", **NOTE)
    ax.text(4.86, 9.72, "class probability", ha="right", **NOTE)
    (second, chosen), rows = np.argsort(p)[-2:], iter(range(9, -1, -1))

    def grow(node, depth=0):
        """Draw a question and all below it. Returns its place and its classes."""
        if isinstance(node, int):
            y, style = next(rows), dict(color=RULE, weight="bold") if node == chosen else {}
            ax.text(3.18, y, CLASSES[node], va="center", **style)
            style = style or (dict(weight="bold") if node == second else dict(color=GREY))
            ax.text(4.86, y, f"{p[node]:.2f}", ha="right", va="center", **style)
            return 3.11, y, [node]
        x, sides = (0.50, 1.08, 1.66, 2.28, 2.84)[depth], [grow(side, depth + 1) for side in node[1:]]
        y, classes = (sides[0][1] + sides[1][1]) / 2, sides[0][2] + sides[1][2]
        for x1, y1, side in sides:  # the width of a branch grows with the probability of its answer
            on, lw = chosen in side, 0.7 + 2.6 * p[side].sum() / p[classes].sum()
            ax.plot([x, x + 0.24, x1], [y, y1, y1], color=RULE if on else "#b5b5b5", lw=lw, zorder=1 + on, **ROUND)
        ax.text(x, y, f"{node[0]}\n{p[sides[0][2]].sum() / p[classes].sum():.2f}", ha="center", va="center",
                linespacing=1.05, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GREY, lw=0.7))
        return x, y, classes

    grow(TREE)
    save(fig, "fig01_schematic")


def classes():
    """One galaxy of each class, its maps and four of the 256 features."""
    side, step, height, small = 0.575, 0.61, 4.11, dict(size=8.5, linespacing=1)
    fig = plt.figure(figsize=(W, height))
    for k, (kind, title) in enumerate(MAPS.items()):
        y = height - 0.36 - k * step - side
        write(fig, 0.02, y + side / 2 - 0.035, title.replace(" re", "\nre"), va="center", **small)
        for i in range(10):
            show(box(fig, 0.98 + i * step, y, side, side), i + 1, kind)
    for k, title in enumerate(("a  axis ratio", "b  bar excess", "c  lopsidedness", "d  radial variation")):
        write(fig, 0.02, (3.5 - k) * 0.16, title, **NOTE | small | {"va": "center"})
        for i, value in enumerate(d["values"][k]):
            write(fig, 0.98 + i * step + side / 2, (3.5 - k) * 0.16, f"{value:.2f}", ha="center", va="center", **small)
    for i, name in enumerate(NAMES):
        write(fig, 0.98 + i * step + side / 2, height - 0.03, name, ha="center", va="top", **small)
    save(fig, "fig01b_classes")


def gallery():
    """Galaxies on which the classifier differs from the catalogue."""
    side, height = 1.36, 7.04
    fig = plt.figure(figsize=(W, height))
    heads = "this work alone differs from the Galaxy Zoo catalogue", "this work and GZ Evo Large both differ"
    for i, (ours, large, c) in enumerate(zip(d["this_work"], d["gz_evo_large"], d["catalogue"])):
        col, row = divmod(i, 3)
        x, y = col * 3.55 + (3.55 - 2 * side - 0.12) / 2, height - 2.14 - row * 2.16
        if row == 0:
            write(fig, x + 1.42, height - 0.54, heads[col], ha="center", size=7.5, **NOTE)
        for x1, kind in ((x, "image"), (x + 1.48, ("isophotes", "flat", "turn")[row])):
            ax = box(fig, x1, y, side, side)
            show(ax, 11 + i, kind)
            ax.set_title(MAPS[kind])
        order, rows = [ours.argmax(), c], np.arange(2)  # the class of this work above that of the catalogue
        ax = box(fig, x + 1.54, y - 0.38, 1.3, 0.31)
        ax.barh(rows, 1, height=0.66, color="#efefef")
        ax.barh(rows - 0.165, ours[order], height=0.29, color=RULE)
        ax.barh(rows + 0.165, large[order], height=0.29, color=EVO[2])
        ax.set(xlim=(0, 1), ylim=(1.5, -0.5), xticks=[])
        ax.set_yticks(rows, [CLASSES[k] for k in order], weight="bold")
        ax.get_yticklabels()[0].set_color(RULE)
        ax.tick_params(length=0, right=False, pad=5)
        ax.spines[:].set_visible(False)
    marks = [Patch(color=RULE, label="this work"), Patch(color=EVO[2], label="GZ Evo Large")]
    marks += [plt.Line2D([], [], ls="", label="catalogue class")]
    key = fig.legend(handles=marks, loc="upper center", bbox_to_anchor=(0.5, 1), ncol=3, columnspacing=2,
                     handlelength=1.4, borderaxespad=0)
    key.get_texts()[2].set_weight("bold")
    save(fig, "fig05_gallery")


def loss_axis(ax, low, high):
    ticks = [t for t in (0.3, 0.4, 0.6, 1, 2, 3) if low <= t <= high]
    ax.set_yscale("log")
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_yticks([], minor=True)
    ax.set_ylim(low, high)


def curves(ax, table, keys, scale, systems, ms=3.4, alpha=0.13, **want):
    """The mean of the draws for each system, with a band for their range on some. Returns all scores drawn."""
    seen = []
    for system, (lw, zorder) in systems.items():
        rows, (label, color, fmt) = pick(table, system=system, **want), LINES[system]
        x, y, low, high = rows["labels"], *(scale * rows[k] for k in keys)
        hollow = system in ("full_design", "features_alone")
        if not hollow and system not in ("gz_evo_nano", "gz_evo_base"):
            ax.fill_between(x, low, high, color=color, alpha=alpha, lw=0)
        style = dict(ms=ms, mfc="white", mew=0.9) if hollow else dict(ms=3.5)
        ax.plot(x, y, fmt, color=color, lw=lw, label=label, zorder=zorder, **style)
        seen += [y] if hollow else [low, high]
    ax.set_xscale("log")
    ax.set_xticks([10, 100, 1000], ["10", "100", "1,000"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(x.min() / 1.7, x.max() * 1.35)
    return seen


def scores(name, galaxies, systems, order, *space):
    """Three scores against the number of labelled galaxies."""
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.08), constrained_layout=True)
    for ax, (key, title, scale) in zip(axes, SCORES):
        seen = curves(ax, test, (key, f"{key}_lowest", f"{key}_highest"), scale, systems, galaxies=galaxies)
        ax.set(xlabel="training labels", ylabel=title)
        if scale == 1:
            loss_axis(ax, 0.9 * np.min(seen), 1.1 * np.max(seen))
        else:
            ax.set_ylim(5 * np.floor(np.min(seen) / 5 - 0.2), 100)
    handles = *ax.lines, plt.Line2D([], [], ls="", label=" ")
    legend(fig, [handles[k] for k in order], *space)
    save(fig, name)


def by_question():
    """Balanced accuracy on each question of the tree, on the four-band galaxies."""
    systems = dict(aion_large=(1.4, 2), gz_evo_large=(1.4, 2), full_design=(0.9, 4), classifier=(2.2, 2))
    fig, axes = plt.subplots(3, 3, figsize=(W, 4.6), sharex=True, sharey=True, constrained_layout=True)
    for ax, (question, title) in zip(axes.flat, QUESTIONS.items()):
        curves(ax, questions, ("balanced_accuracy", "lowest", "highest"), 100, systems, 3.2, 0.14, question=question)
        ax.set(ylim=(38, 101.5), yticks=[40, 60, 80, 100], title=title)
    fig.supxlabel("training labels", size=9.5)
    fig.supylabel("balanced accuracy [%]", size=9.5)
    legend(fig, ax.lines[::-1], 4, 1.3, x=0.53)
    save(fig, "fig04_questions")


def size():
    """Three scores against the number of values fitted before any label is read, on the four-band galaxies."""
    fitted = dict(zip(sizes["system"], sizes["fitted_values"]))
    names = list(fitted)  # the five sizes of the classifier, its four larger versions and the six networks
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.9), constrained_layout=True, sharex=True)
    for n, line in zip((32, 1024), axes):
        for ax, (key, title, scale) in zip(line, SCORES):
            rows = pick(test, galaxies="four-band", labels=n)
            score = dict(zip(rows["system"], scale * rows[key]))
            x, y = np.array([(fitted[k], score[k]) for k in names]).T
            ax.axhline(score["gz_evo_large"], color=EVO[2], ls="--", lw=1.1, alpha=0.7, zorder=1)
            ax.axhline(score["aion_large"], color=AION[1], ls=":", lw=1.2, alpha=0.7, zorder=1)
            ax.scatter(x[9:12], y[9:12], s=22, marker="s", fc=EVO[2], ec=EVO[0], lw=0.6, zorder=4)
            ax.scatter(x[12:], y[12:], s=26, marker="^", fc=AION[1], ec=AION[2], lw=0.8, zorder=4)
            ax.plot(x[4:9], y[4:9], color=DEEP, ls=DASH, lw=1, zorder=2)
            ax.plot(x[:5], y[:5], color=RULE, lw=1.2, zorder=2)
            ax.scatter(x[:5], y[:5], s=13, color=RULE, lw=0.8, zorder=3)
            ax.scatter(x[5:9], y[5:9], s=24, fc="white", ec=DEEP, lw=1.1, zorder=3)
            ax.scatter(x[4], y[4], s=62, fc=RULE, ec="white", lw=0.9, zorder=5)
            ax.set(xscale="log", xlim=(1.5e2, 3e9), xticks=[1e3, 1e5, 1e7, 1e9], ylabel=title)
            ax.xaxis.set_minor_formatter(NullFormatter())
            if scale == 1:
                loss_axis(ax, 0.27, 2.2)
            else:
                ax.set_ylim(36 if key == "top1" else 52, 100)
        line[0].text(0.05, 0.94, f"{n:,} training labels", transform=line[0].transAxes, va="top", size=8.5,
                     bbox=dict(fc="white", ec="none", pad=1), zorder=6)
    for ax in axes[1]:
        ax.set_xlabel("fitted values")
    marks = (
        dict(label="this work", color=RULE, marker="o", lw=1.2, ms=6.5, mec="white"),
        dict(label="other sizes", color=RULE, marker="o", lw=1.2, ms=3.2),
        dict(label="larger versions", color=DEEP, marker="o", ls=DASH, lw=1, ms=4.6, mfc="white"),
        dict(label="GZ Evo", color=EVO[2], marker="s", ls="--", lw=1.1, ms=4.5),
        dict(label="AION-1", color=AION[1], marker="^", ls=":", lw=1.2, ms=5, mec=AION[2]),
    )
    legend(fig, [plt.Line2D([], [], **style) for style in marks], 5, 1.1, 1.9, 0.4)
    save(fig, "fig06_size")


schematic()
classes()
gallery()
nets = {k: (1.3, 3) for k in ("gz_evo_nano", "gz_evo_base", "gz_evo_large")}
scores("fig02_scaling", "all", nets | dict(full_design=(0.9, 2), classifier=(2.4, 5)), (4, 0, 3, 1, 5, 2), 3, 1.5)
nets = {k: (1.4, 3) for k in ("aion_base", "aion_large", "aion_xl")}
scores("fig03_aion", "four-band", nets | dict(features_alone=(0.9, 2), classifier=(2.4, 5)), (4, 3, 0, 1, 2), 5, 1,
       1.8, 0.4)
by_question()
size()
