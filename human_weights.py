"""Human listeners' cue weights, computed exactly like the paper's individual-level
analysis (and like cue_weights.py does for the layers), so they can be drawn in the
same plot as the models.

Input: the trial-level perception file (tab separated):
    sub  file  vot  f0  closure  choice
    file = <task>_<vot>_<f0>_<closure>.wav ; task 'pu' = Korean /pu/ continuum,
    'pa' = English /pa/ continuum.
    Korean choice  : 'len' | 'for' | 'asp'      (lenis / fortis / aspirated)
    English choice : 0 | 1                      (1 = voiceless /p/; assumed, see below)

Per listener and per pair (same pairs and orientation as config.PAIRS):
    subset trials to the two categories of the pair, then
    glm(choice ~ vot_z + f0_z + closure_z, family = binomial)
with z-scores (n-1 sd) computed over the stimulus set of that task, i.e. the same
definition stimuli.add_standardized_cues uses for the model stimuli.

English choice coding is not documented in the file. In these data P(choice = 1)
rises with both VOT and f0, so 1 is treated as the voiceless response (/p/), the
same orientation as the model's 'voicing' pair (beta for P(p)).

This module does not import config or torch, so it runs anywhere:
    python human_weights.py perception_data.txt -o results/human_weights_by_subject.csv
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from boundary import UNITS, boundary_from_beta, slopes

CUES = ["vot", "f0", "closure"]

# task prefix -> (pair name -> (reference, modelled)); identical to config.PAIRS
TASKS = {
    "pu": {  # Korean
        "label_map": {"len": "lenis", "for": "fortis", "asp": "aspirated"},
        "pairs": {
            "for_len": ("fortis", "lenis"),
            "for_asp": ("aspirated", "fortis"),
            "len_asp": ("aspirated", "lenis"),
        },
    },
    "pa": {  # English
        "label_map": {"0": "b", "1": "p"},
        "pairs": {"voicing": ("b", "p")},
    },
}

# |beta| beyond this on z-scored cues means (quasi-)complete separation: the ML
# estimate does not exist, the number is an artefact of the optimiser.
SEPARATION_BETA = 15.0


def load_perception(path):
    d = pd.read_csv(path, sep="\t", dtype=str)
    need = {"sub", "file", "vot", "f0", "closure", "choice"}
    if need - set(d.columns):
        raise ValueError(f"{path} lacks columns {need - set(d.columns)}")
    d["task"] = d["file"].str.split("_").str[0]
    unknown = set(d["task"]) - set(TASKS)
    if unknown:
        raise ValueError(f"unknown task prefixes in 'file': {unknown}; expected {list(TASKS)}")
    for c in CUES:                      # '000', '040', '-20' -> ints
        d[c] = d[c].astype(int)
    d["sub"] = d["sub"].astype(str)
    d["category"] = [TASKS[t]["label_map"][str(c)] for t, c in zip(d["task"], d["choice"])]
    return d


def standardize(d):
    """z-score each cue over the unique stimuli of its task (n-1 sd)."""
    out = []
    for task, g in d.groupby("task"):
        g = g.copy()
        stim = g.drop_duplicates("file")
        for c in CUES:
            x = stim[c].astype(float)
            if x.max() - x.min() == 0:
                g[c + "_z"] = np.nan          # cue not manipulated in this task
            else:
                g[c + "_z"] = (g[c] - x.mean()) / x.std(ddof=1)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def _fit(g, ref, mod):
    """Binomial GLM on the trials answered ref or mod. Returns a dict of results."""
    g = g[g["category"].isin([ref, mod])]
    usable = [c for c in CUES if g[c + "_z"].notna().all()]
    res = {c: np.nan for c in CUES}
    res.update(intercept=np.nan, n_trials=len(g), converged=False, separated=False)
    y = (g["category"] == mod).astype(float).to_numpy()
    if len(g) < 10 or y.min() == y.max() or not usable:
        return res                                         # one-sided answers: no fit
    X = sm.add_constant(g[[c + "_z" for c in usable]].to_numpy(float), has_constant="add")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    except Exception:
        return res
    b = np.asarray(fit.params)
    res["converged"] = bool(fit.converged) and bool(np.all(np.isfinite(b)))
    res["separated"] = bool(np.nanmax(np.abs(b[1:])) > SEPARATION_BETA) if len(b) > 1 else False
    res["intercept"] = b[0]
    for c, v in zip(usable, b[1:]):
        res[c] = v
    return res


def cue_shares(res):
    """|beta| of each estimated cue / sum of |beta| over estimated cues (sums to 1)."""
    a = {c: abs(res[c]) for c in CUES}
    tot = sum(v for v in a.values() if np.isfinite(v))
    return {f"share_{c}": (v / tot if np.isfinite(v) and tot > 0 else np.nan) for c, v in a.items()}


def human_weights(d):
    """-> one row per (listener, pair) with signed betas, like cue_weights.weights_by_layer."""
    d = standardize(d)
    rows = []
    for (task, sub), g in d.groupby(["task", "sub"]):
        for pair, (ref, mod) in TASKS[task]["pairs"].items():
            r = _fit(g, ref, mod)
            rows.append({"task": task, "sub": sub, "pair": pair, "modelled": mod, "reference": ref,
                         **{c: r[c] for c in CUES}, "intercept": r["intercept"],
                         **cue_shares(r), "n_trials": r["n_trials"], "converged": r["converged"],
                         "separated": r["separated"]})
    return pd.DataFrame(rows)


def usable_listeners(hw):
    """Fits that exist and are not (quasi-)separated."""
    return hw[hw["converged"] & ~hw["separated"]]


def summarize(hw):
    """Mean / SD / SE of the signed betas over listeners, per pair and cue."""
    u = usable_listeners(hw)
    rows = []
    for pair, g in u.groupby("pair"):
        for c in CUES:
            x = g[c].dropna()
            if len(x):
                rows.append({"pair": pair, "cue": c, "n_listeners": len(x), "mean": x.mean(),
                             "sd": x.std(ddof=1), "se": x.std(ddof=1) / np.sqrt(len(x)),
                             "mean_abs": x.abs().mean(),
                             "mean_share": g[f"share_{c}"].mean()})
    return pd.DataFrame(rows)


def human_boundaries(d, hw):
    """The listeners' boundaries in stimulus units (see boundary.py), one row per
    (listener, pair, cue): boundary, slopes, and the observed proportion of the modelled
    response at the lowest and highest value of the cue (averaged over the other cues).
    `usable` marks fits that are converged and not separated; only those are summarised."""
    d = standardize(d)
    scal = {}
    for task, g in d.groupby("task"):
        stim = g.drop_duplicates("file")
        for c in CUES:
            x = stim[c].astype(float)
            if x.max() - x.min() > 0:
                scal[(task, c)] = dict(mean=x.mean(), sd=x.std(ddof=1), min=x.min(), max=x.max())
    trials = {k: g for k, g in d.groupby(["task", "sub"])}
    rows = []
    for _, r in hw.iterrows():
        g = trials[(r["task"], r["sub"])]
        g = g[g["category"].isin([r["reference"], r["modelled"]])]
        y = (g["category"] == r["modelled"]).astype(float).to_numpy()
        usable = bool(r["converged"] and not r["separated"])
        for c in CUES:
            if (r["task"], c) not in scal:
                continue
            s, b = scal[(r["task"], c)], r[c]
            bnd = boundary_from_beta(s["mean"], s["sd"], r["intercept"], b)
            lpu, ppu = slopes(s["sd"], b)
            x = g[c].to_numpy(float)
            lo = float(y[x == s["min"]].mean()) if (x == s["min"]).any() else np.nan
            hi = float(y[x == s["max"]].mean()) if (x == s["max"]).any() else np.nan
            rows.append(dict(
                task=r["task"], sub=r["sub"], pair=r["pair"], cue=c, unit=UNITS[c], beta=b,
                boundary=bnd, boundary_in_range=bool(np.isfinite(bnd) and s["min"] <= bnd <= s["max"]),
                stim_min=s["min"], stim_max=s["max"], slope_logit_per_unit=lpu, p_per_unit=ppu,
                p_low=lo, p_high=hi, p_range=hi - lo, usable=usable))
    return pd.DataFrame(rows)


def summarize_boundaries(hb):
    """Per pair and cue over usable listeners. Boundaries are ratios, so a listener with a
    near-zero beta has an enormous one: report the median and quartiles, and how many
    listeners have a boundary inside the stimulus range at all. p_low / p_high are
    undefined for a listener who gave no answer from this pair at that end of the cue (all
    its trials there went to the third category); n_with_p_range counts those who did, and
    the p_* means are over them."""
    rows = []
    for (pair, cue), g in hb[hb["usable"]].groupby(["pair", "cue"]):
        b = g["boundary"].dropna()
        rows.append(dict(
            pair=pair, cue=cue, unit=g["unit"].iloc[0], n_listeners=len(g),
            n_boundary_in_range=int(g["boundary_in_range"].sum()),
            boundary_median=b.median(), boundary_q25=b.quantile(.25), boundary_q75=b.quantile(.75),
            n_with_p_range=int(g["p_range"].notna().sum()),
            p_low_mean=g["p_low"].mean(), p_high_mean=g["p_high"].mean(),
            p_range_mean=g["p_range"].mean(), p_range_sd=g["p_range"].std(ddof=1)))
    return pd.DataFrame(rows)


def main(args):
    d = load_perception(args.data)
    hw = human_weights(d)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    hw.to_csv(out, index=False)
    s = summarize(hw)
    s.to_csv(out.with_name(out.stem.replace("_by_subject", "") + "_summary.csv"), index=False)
    hb = human_boundaries(d, hw)
    hb.to_csv(out.with_name(out.stem.replace("_by_subject", "") .replace("weights", "boundaries")
                            + "_by_subject.csv"), index=False)
    sb = summarize_boundaries(hb)
    sb.to_csv(out.with_name(out.stem.replace("_by_subject", "").replace("weights", "boundaries")
                            + "_summary.csv"), index=False)
    bad = hw[~(hw["converged"] & ~hw["separated"])]
    print(f"{hw['sub'].nunique()} listeners, {len(hw)} fits -> {out}")
    if len(bad):
        print(f"excluded from group summaries ({len(bad)} fits: no fit, not converged or separated):")
        print(bad[["sub", "pair", "n_trials", "converged", "separated"]].to_string(index=False))
    print(s.round(2).to_string(index=False))
    print("\nboundaries in stimulus units (median over usable listeners):")
    print(sb.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="tab-separated perception file (sub, file, vot, f0, closure, choice)")
    ap.add_argument("-o", "--out", default="results/human_weights_by_subject.csv")
    main(ap.parse_args())