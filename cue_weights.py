"""Step 6: cue weights, following the paper's individual-level perception analysis.

Paper (R):
    for each pair, subset(data_per_kor, choice != <third category>)
    glm(choice ~ adur_norm + f0_norm + cdur_norm, family = "binomial")
    weights = the beta coefficients (signed, on z-scored cues, no interactions)

With two classes (TIMIT b/p) there is one pair and p_A + p_B = 1, so this is
exactly the paper's English glm, fitted to P(p).

Here each HuBERT layer plays the role of one listener. The model gives graded
probabilities (p_A, p_B, p_C) per stimulus instead of discrete trials.
Dropping the trials answered C leaves, in expectation, a fraction (p_A + p_B) of
the trials, of which a share p_B / (p_A + p_B) are B. The binomial
log-likelihood of those kept trials is, up to a constant,

    sum_stim (p_A + p_B) * [ y log q + (1 - y) log(1 - q) ],  y = p_B / (p_A + p_B)

so the exact analogue of the R subset + glm is a fractional-response binomial
GLM on y with variance weights (p_A + p_B). Set weight_by_pair_mass=False to
fit the conditional probability with every stimulus weighted equally instead.

Betas are reported raw and signed (as in the paper's tables), plus the relative weight of
each cue, share_<cue> = |b_cue| / sum of |b| over all estimated cues (VOT, f0
and closure; sums to 1; a cue that does not vary is left out).
Because responses are fractional, GLM standard errors / p-values are not
trial-based and are not reported.

Fit quality: every fit also reports `dev_explained` (share of the null deviance
the three cues account for, main effects only). The paper checked that adding
interactions did not improve fit; a low value here means a layer's decisions are
not well described by a linear-in-the-cues model and its betas should be read
with care.

multinomial_weights_by_layer() is the paper's GROUP analysis (section 3.1.3): one
multinomial logit over all classes, first class alphabetically as the reference
(R's default level: Aspirated for Korean, b for English), no interactions,
fitted to the layer's soft probabilities.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize

from config import CLASSES, CUE_COLS, CUE_NAMES, PAIRS


def prob_col(c):
    return f"p_{c}"


def pairwise_glm(df, ref, mod, cues=CUE_COLS, weight_by_pair_mass=True, eps=1e-6):
    """Fit P(mod | ref or mod) ~ cues.
    Returns (betas dict, intercept, converged, deviance explained).

    A cue whose z column is NaN (it did not vary across stimuli) is left out of
    the model and its beta is NaN."""
    names = dict(zip(CUE_COLS, CUE_NAMES))
    betas = {names[c]: np.nan for c in cues}
    usable = [c for c in cues if df[c].notna().all()]
    pa = df[prob_col(ref)].to_numpy(float)
    pb = df[prob_col(mod)].to_numpy(float)
    mass = pa + pb
    keep = mass > eps
    y = np.clip(pb[keep] / mass[keep], eps, 1 - eps)
    X = sm.add_constant(df.loc[keep, usable].to_numpy(float), has_constant="add")
    w = mass[keep] if weight_by_pair_mass else np.ones(keep.sum())
    b0, dev_expl = np.nan, np.nan
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=w).fit()
        b = np.asarray(fit.params)
        ok = bool(fit.converged) and np.all(np.isfinite(b))
        b0 = b[0]
        for c, v in zip(usable, b[1:]):
            betas[names[c]] = v
        if fit.null_deviance > 0:
            dev_expl = 1 - fit.deviance / fit.null_deviance
    except Exception:
        ok = False
    return betas, b0, ok, dev_expl


def cue_shares(betas, names=CUE_NAMES):
    """Each cue's share of the summed |beta| over the cues that were estimated
    (sums to 1; a dropped/constant cue has NaN beta, gets NaN share and is not in
    the denominator)."""
    a = {n: abs(betas[n]) for n in names}
    tot = sum(v for v in a.values() if np.isfinite(v))
    return {f"share_{n}": (v / tot if np.isfinite(v) and tot > 0 else np.nan) for n, v in a.items()}


def collapse_classes(long_df, mapping, classes=CLASSES):
    """Add p_<new> = sum of p_<old> over mapping[new] (e.g. {"b": ["lenis"], "p": ["aspirated"]}).
    Classes that appear in no list are left out: their probability is simply not in
    p_b + p_p, which is then the pair mass the GLM weights by. A class may be used once."""
    used = [c for v in mapping.values() for c in v]
    unknown = sorted(set(used) - set(classes))
    if unknown:
        raise ValueError(f"unknown class(es) {unknown}; the model's classes are {list(classes)}")
    if len(used) != len(set(used)):
        raise ValueError(f"a class is assigned to both sides: {mapping}")
    out = long_df.copy()
    for new, olds in mapping.items():
        if not olds:
            raise ValueError(f"nothing assigned to '{new}'")
        out[prob_col(new)] = sum(out[prob_col(o)] for o in olds)
    return out


def weights_by_layer(long_df, layer_col="layer", weight_by_pair_mass=True, pairs=None):
    """long_df: one row per (stimulus, layer) with p_<class> and *_z cue columns.
    pairs: {name: (reference, modelled)}, default config.PAIRS (L2 passes config.L2_PAIRS).
    -> one row per (layer, pair) with signed betas for each cue."""
    pairs = pairs or PAIRS
    rows = []
    for layer, g in long_df.groupby(layer_col):
        for pair, (ref, mod) in pairs.items():
            betas, b0, ok, dev_expl = pairwise_glm(g, ref, mod, weight_by_pair_mass=weight_by_pair_mass)
            dropped = [n for n, c in zip(CUE_NAMES, CUE_COLS) if g[c].isna().any()]
            rows.append({
                layer_col: layer, "pair": pair, "modelled": mod, "reference": ref,
                **betas, "intercept": b0,
                **cue_shares(betas),          # share_<cue>: all cues, sums to 1
                "cues_dropped": ",".join(dropped),
                "mean_pair_mass": float((g[prob_col(ref)] + g[prob_col(mod)]).mean()),
                "dev_explained": dev_expl,
                "converged": ok,
            })
    return pd.DataFrame(rows)


def wide_table(weights, layer_col="layer", pairs=None):
    """Paper-style table: one row per layer, columns <pair>_<cue>."""
    pairs = pairs or PAIRS
    w = weights.pivot(index=layer_col, columns="pair", values=CUE_NAMES)
    w.columns = [f"{pair}_{cue}" for cue, pair in w.columns]
    order = [f"{p}_{c}" for p in pairs for c in CUE_NAMES]
    return w[order].reset_index()


def multinomial_glm(df, classes=CLASSES, cues=CUE_COLS, eps=1e-6):
    """Multinomial logit of the layer's soft decisions on the cues.

    Minimises the cross-entropy between the layer's probabilities p_ik and the
    model's softmax, with class classes[0] as the reference (all its
    coefficients fixed at 0). With hard 0/1 labels this is exactly R's
    nnet::multinom without interactions.
    Returns ({(class, cue): beta}, {class: intercept}, converged, deviance explained)."""
    names = dict(zip(CUE_COLS, CUE_NAMES))
    usable = [c for c in cues if df[c].notna().all()]
    P = np.clip(df[[prob_col(c) for c in classes]].to_numpy(float), eps, None)
    P /= P.sum(axis=1, keepdims=True)
    X = np.column_stack([np.ones(len(df)), df[usable].to_numpy(float)])
    K, d = len(classes), X.shape[1]

    def loss_and_grad(theta):
        B = theta.reshape(K - 1, d)
        eta = np.column_stack([np.zeros(len(X)), X @ B.T])      # reference: eta = 0
        eta -= eta.max(axis=1, keepdims=True)
        logp = eta - np.log(np.exp(eta).sum(axis=1, keepdims=True))
        S = np.exp(logp)
        return -(P * logp).sum(), ((S - P)[:, 1:].T @ X).ravel()

    res = minimize(loss_and_grad, np.zeros((K - 1) * d), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=2000))
    B = res.x.reshape(K - 1, d)

    # deviance explained vs an intercept-only model (KL to the soft labels)
    entropy = -(P * np.log(P)).sum()
    marginal = P.mean(axis=0)
    null_dev = -(P * np.log(marginal)).sum() - entropy
    dev_expl = 1 - (res.fun - entropy) / null_dev if null_dev > 0 else np.nan

    betas = {(cls, names[c]): np.nan for cls in classes[1:] for c in cues}
    for k, cls in enumerate(classes[1:]):
        for c, v in zip(usable, B[k, 1:]):
            betas[(cls, names[c])] = v
    intercepts = {cls: B[k, 0] for k, cls in enumerate(classes[1:])}
    return betas, intercepts, bool(res.success), dev_expl


def multinomial_weights_by_layer(long_df, layer_col="layer", classes=CLASSES):
    """Paper-style group table: one row per (layer, non-reference class)."""
    rows = []
    for layer, g in long_df.groupby(layer_col):
        betas, icpt, ok, dev_expl = multinomial_glm(g, classes)
        for cls in classes[1:]:
            rows.append({
                layer_col: layer, "class": cls, "reference": classes[0],
                **{n: betas[(cls, n)] for n in CUE_NAMES},
                "intercept": icpt[cls], "dev_explained": dev_expl, "converged": ok,
            })
    return pd.DataFrame(rows)