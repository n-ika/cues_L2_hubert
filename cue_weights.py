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

Betas are reported raw and signed (as in the paper's tables), plus the paper's
relative VOT weight  rel = |b_vot| / (|b_vot| + |b_f0|).
Because responses are fractional, GLM standard errors / p-values are not
trial-based and are not reported.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from config import CUE_COLS, CUE_NAMES, PAIRS


def prob_col(c):
    return f"p_{c}"


def pairwise_glm(df, ref, mod, cues=CUE_COLS, weight_by_pair_mass=True, eps=1e-6):
    """Fit P(mod | ref or mod) ~ cues. Returns (betas dict, intercept, converged)."""
    pa = df[prob_col(ref)].to_numpy(float)
    pb = df[prob_col(mod)].to_numpy(float)
    mass = pa + pb
    keep = mass > eps
    y = np.clip(pb[keep] / mass[keep], eps, 1 - eps)
    X = sm.add_constant(df.loc[keep, list(cues)].to_numpy(float), has_constant="add")
    w = mass[keep] if weight_by_pair_mass else np.ones(keep.sum())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=w).fit()
        b = np.asarray(fit.params)
        ok = bool(fit.converged) and np.all(np.isfinite(b))
    except Exception:
        b, ok = np.full(len(cues) + 1, np.nan), False
    return dict(zip(CUE_NAMES, b[1:])), b[0], ok


def weights_by_layer(long_df, layer_col="layer", weight_by_pair_mass=True):
    """long_df: one row per (stimulus, layer) with p_<class> and *_z cue columns.
    -> one row per (layer, pair) with signed betas for each cue."""
    rows = []
    for layer, g in long_df.groupby(layer_col):
        for pair, (ref, mod) in PAIRS.items():
            betas, b0, ok = pairwise_glm(g, ref, mod, weight_by_pair_mass=weight_by_pair_mass)
            vot, f0 = abs(betas["vot"]), abs(betas["f0"])
            rows.append({
                layer_col: layer, "pair": pair, "modelled": mod, "reference": ref,
                **betas, "intercept": b0,
                "rel": vot / (vot + f0) if (vot + f0) > 0 else np.nan,
                "mean_pair_mass": float((g[prob_col(ref)] + g[prob_col(mod)]).mean()),
                "converged": ok,
            })
    return pd.DataFrame(rows)


def wide_table(weights, layer_col="layer"):
    """Paper-style table: one row per layer, columns <pair>_<cue>."""
    w = weights.pivot(index=layer_col, columns="pair", values=CUE_NAMES)
    w.columns = [f"{pair}_{cue}" for cue, pair in w.columns]
    order = [f"{p}_{c}" for p in PAIRS for c in CUE_NAMES]
    return w[order].reset_index()
