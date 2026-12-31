"""Second layer of the larger versions: GPs from the features of an image to the votes of five Galaxy Zoo campaigns.
    model = fit(raw, similar, votes, landmarks, products)
    answers, strength = predict(model, raw, similar)
raw holds 10832 numbers for each galaxy: the first 3888 features of named.py, then the 6944 of structure.patches.
similar holds its 2048 values of structure.similarity. votes gives for each campaign the rows of its galaxies and the
counts of their votes, in the order of CAMPAIGNS. landmarks lists the 2048 galaxies of the dictionary of structure.py.
"More features" fits the vote fractions. "More vote targets" fits the products of every pair of fractions and adds a
polynomial kernel with 4096 example galaxies (products=True). The answers of an image are the mean of three views."""

import numpy as np
from numpy import arange, clip, column_stack, exp, maximum, minimum, sqrt
from scipy.linalg import block_diag, cho_factor, cho_solve
from scipy.special import betainc

ARMS, WINDING = "1 2 3 4 more unknown", "tight medium loose"
# The answers to each question in the order of the vote tables, with one name for the same answer in every campaign.
CAMPAIGNS = dict(
    desi=dict(smooth="smooth featured artifact", edge="yes no", spiral="yes no", bar="strong weak no",
              size="dominant large moderate small none", round="round between cigar", bulge="boxy none rounded",
              winding=WINDING, arms=ARMS, merging="none minor major merger"),
    dr12=dict(smooth="smooth featured artifact", edge="yes no", spiral="yes no", bar="strong no",
              size="dominant obvious none", round="round between cigar", bulge="boxy none rounded", winding=WINDING,
              arms="1 2 3 4 more", merging="none tidal both merger"),
    gz2=dict(smooth="smooth featured artifact", edge="yes no", spiral="yes no", bar="strong no",
             size="dominant obvious noticeable none", odd="yes no", round="round between cigar",
             bulge="rounded boxy none", winding=WINDING, arms=ARMS),
    hubble=dict(smooth="smooth featured artifact", round="round between cigar", clumpy="yes no", clumps=ARMS,
                edge="yes no", bulge="rounded boxy none", bar="strong no", spiral="yes no", winding=WINDING,
                arms=ARMS, size="none noticeable obvious dominant", symmetric="yes no", embedded="yes no"),
    candels=dict(smooth="smooth featured artifact", round="round between cigar", clumpy="yes no", edge="yes no",
                 bulge="yes none", bar="strong no", spiral="yes no", winding=WINDING, arms=ARMS,
                 size="none obvious dominant", merging="merger tidal both none"),
)
GALAXIES = dict(desi=266043, dr12=36871, gz2=95130, hubble=66419, candels=19961)
# Each question of the tree of classes: the question of the votes, its answers on the yes side and on the no side.
SIDES = (
    ("merging", "major merger tidal both", "none"), ("merging", "merger", "major minor tidal"),
    ("smooth", "smooth", "featured"), ("round", "cigar", "round between"), ("round", "round", "between"),
    ("edge", "yes", "no"), ("bulge", "yes boxy rounded", "none"), ("bar", "strong", "no"),
    ("winding", "tight", "loose"),
)
WIDTHS = 22, 408, 738, 162, 37, 958, 1051, 224, 288, 2720, 1440, 1920, 864  # families of features, then of patches
SCALE = np.repeat(sqrt(np.multiply(WIDTHS, (5, 5, 5, 5, 5, 1, 1, 2, 2, 1, 1, 1, 1), dtype="f4")), WIDTHS)
LIGHT, SPIRAL, COHERENCE, BARS, PATCHES = map(slice, (0, 1367, 2325, 3376, 3888), (1367, 2325, 3376, 3888, 10832))


def columns(campaign, question, answers=None):
    """Columns of the vote table of a campaign that hold the given answers to a question."""
    names = [(q, a) for q, v in CAMPAIGNS[campaign].items() for a in v.split()]
    return [i for i, (q, a) in enumerate(names) if q == question and (answers is None or a in answers.split())]


def targets(votes, campaign, products):
    """Vote fractions, or the products of every pair, and the chance of each class that the campaign can tell apart."""
    z = votes.astype("f4") / votes[:, :3].sum(1, keepdims=True).astype("f4")

    def part(question, answers=None):
        return z[:, columns(campaign, question, answers)].sum(1)

    def share(question, answers, half="-"):
        return (part(question, answers) + 0.5 * part(question, half)) / maximum(part(question), 1e-8)

    calm = share("merging", "none", "minor") if "merging" in CAMPAIGNS[campaign] else 1
    arms = calm * part("spiral", "yes")
    free = arms * share("bar", "no", "weak")
    paths = [share("merging", "major tidal", "minor both"), share("merging", "merger", "both")] if np.ndim(calm) else []
    paths += [calm * part("round", k) for k in ("round", "between", "cigar")]
    paths += [arms * share("bar", "strong", "weak"), free * share("winding", "tight", "medium")]
    paths += [free * share("winding", "loose", "medium")]
    paths += [calm * part("bulge", k) for k in ("none", "yes boxy rounded")]
    i, j = np.triu_indices(z.shape[1])
    return column_stack([z[:, i] * z[:, j] if products else z, *paths])


def strengths(votes, campaign, question):
    """Mean strength of the bar or of the winding, its two extreme answers, and the chance of five equal ranges."""
    sides = (columns(campaign, question, k) for k in ("strong tight", "weak medium", "no loose"))
    yes, middle, no = (votes[:, k].sum(1) * 1.0 for k in sides)
    a, b, n = yes + 0.5 * middle + 0.5, no + 0.5 * middle + 0.5, yes + middle + no
    ranges = np.diff(betainc(a[:, None], b[:, None], np.linspace(0, 1, 6)), axis=1)
    return column_stack([a / (a + b), yes / maximum(n, 1), no / maximum(n, 1), ranges]), minimum(n / 20, 1)


def scaled(model, raw):
    return np.arcsinh(clip((raw - model["mean"]) / model["spread"], -12, 12)) / SCALE


def near(a, b):
    return exp(-maximum((a * a).sum(1)[:, None] + (b * b).sum(1) - 2 * (a @ b.T), 0))


def cubic(a, b):
    v = a @ b.T
    return 0.5 * v * v * (1 + v)


def joint(z):
    """Four sets of features, each scaled to the same length."""
    parts = (z[:, k] for k in (LIGHT, PATCHES, SPIRAL, COHERENCE))
    return 0.5 * column_stack([v / maximum(sqrt((v * v).sum(1, keepdims=True)), 1e-6) for v in parts])


def pair(z):
    return column_stack([z[:, LIGHT], z[:, BARS]]) / sqrt(np.float32(2))


def designs(model, z, similar):
    """Columns of the regressions for the votes, and for the strength of the bar and of the winding."""
    first = [similar, z[:, LIGHT], near(z[:, LIGHT], model["landmarks"][:, LIGHT])]
    votes = [z[:, PATCHES], z[:, SPIRAL], near(z[:, SPIRAL], model["landmarks"][:, SPIRAL]), z[:, COHERENCE]]
    votes += [cubic(joint(z), model["examples"])] if "examples" in model else []
    return column_stack(first + votes), column_stack([*first, z[:, BARS], near(pair(z), model["bars"])])


def solve(design, rows, y, w, penalty):
    """Ridge regression with a free intercept, from its weighted normal equations. The last row is the intercept."""
    a, b, total, mass = 0.25 * penalty, 0, 0, w.sum()
    a.flat[:: len(a) + 1] += 0.015
    for i in np.array_split(arange(len(rows)), len(rows) // 4096 + 1):
        x = design(rows[i]).astype(float)
        e = x * w[i, None]
        total, b = total + e.sum(0), b + e.T @ y[i]
        a += e.T @ x
    a -= np.outer(total, total) / mass
    beta = cho_solve(cho_factor(a, overwrite_a=True), b - np.outer(total, w @ y) / mass)
    return np.vstack([beta, (w @ y - total @ beta) / mass]).astype("f4")


def fit(raw, similar, votes, landmarks, products=False):
    rows = np.sort(np.concatenate([k for k, _ in votes.values()]))
    more = np.random.default_rng(816).choice(np.setdiff1d(rows, landmarks), 2048, replace=False)
    bars = np.sort(np.random.default_rng(165037).choice(rows, 4096, replace=False))
    source = raw[landmarks], raw[bars]
    mean, spread = (getattr(source[0], k)(0, dtype=float).astype("f4") for k in ("mean", "std"))
    mean[BARS], spread[BARS] = (getattr(source[1][:, BARS], k)(0, dtype=float).astype("f4") for k in ("mean", "std"))
    model = dict(mean=mean, spread=maximum(spread, 1e-5))
    model |= dict(landmarks=scaled(model, source[0]), bars=pair(scaled(model, source[1])))
    if products:
        model["examples"] = joint(scaled(model, raw[np.r_[landmarks, more]]))
    # A kernel block has the kernel between its example galaxies as penalty. A block of features has the identity.
    z, eye, gram = model["landmarks"].astype(float), lambda *k: 2 * np.eye(sum(k)), similar[landmarks].astype(float)
    first = [(gram + gram.T) / 2, eye(1367), 2 * near(z[:, LIGHT], z[:, LIGHT])]
    second = [eye(6944, 958), 2 * near(z[:, SPIRAL], z[:, SPIRAL]), eye(1051)]
    second += [2 * cubic(*[model["examples"].astype(float)] * 2)] if products else []
    penalties = block_diag(*first, *second), block_diag(*first, eye(512), 2 * near(*[model["bars"].astype(float)] * 2))
    used = []
    for name, (rows, counts) in votes.items():
        y, w = targets(counts, name, products), minimum(counts[:, :3].sum(1) / 20, 1)
        model[name] = solve(lambda i: designs(model, scaled(model, raw[i]), similar[i])[0], rows, y, w, penalties[0])
        for question in ("bar", "winding"):
            y, w = strengths(counts, name, question)
            use = w > 0
            used.append(use.sum())
            model[f"{name}_{question}"] = solve(
                lambda i: designs(model, scaled(model, raw[i]), similar[i])[1], rows[use], y[use], w[use], penalties[1])
    model["weights"] = sqrt(np.reshape(used, (-1, 2)).T)  # of each campaign, for the bar and for the winding
    model["weights"] /= model["weights"].sum(1, keepdims=True)
    return model


def predict(model, raw, similar):
    """Answers of each campaign, and the strength of the bar and of the winding (galaxies, 2, 5 campaigns, 8)."""
    votes, bars = designs(model, scaled(model, raw), similar)
    answers = {k: clip(votes @ model[k][:-1] + model[k][-1], 0, 1) for k in CAMPAIGNS}
    names = [[f"{k}_{q}" for k in CAMPAIGNS] for q in ("bar", "winding")]
    strength = [[clip(bars @ model[k][:-1] + model[k][-1], 0, 1) for k in row] for row in names]
    return answers, np.transpose(strength, (2, 0, 1, 3))


def contrasts(answers, products):
    """For each question of the tree, the votes for yes minus those for no, over their sum. Mean over the campaigns."""
    out = []
    for question, *sides in SIDES:
        total = mass = 0
        for name, v in answers.items():
            yes, no = (columns(name, question, k) for k in sides)
            if yes and no:
                a, b = (support(v, name, k)[:, :2].mean(1) if products else v[:, k].sum(1) for k in (yes, no))
                total, mass = total + GALAXIES[name] * (a - b) / (a + b + 0.03), mass + GALAXIES[name]
        out.append(total / mass)
    return column_stack(out)


def support(v, campaign, k):
    """Fraction of some answers and the root of its mean square, from the predicted products of pairs of fractions."""
    n = sum(len(a.split()) for a in CAMPAIGNS[campaign].values())
    index = np.empty((n, n), int)
    index[np.triu_indices(n)] = index.T[np.triu_indices(n)] = arange(n * (n + 1) // 2)
    return column_stack([v[:, index[k][:, :3].ravel()].sum(1), sqrt(v[:, index[np.ix_(k, k)].ravel()].sum(1))])
