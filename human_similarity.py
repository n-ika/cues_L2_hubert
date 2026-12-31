"""How much does each HuBERT layer respond like the human listeners?

Two numbers per layer (and per Korean pair, or per L2 dose), both against the
same human listeners the cue-weight plots use (pu_* trials for Korean L1, pa_*
trials for English L2):

  stimulus_r      Pearson r over the 147 stimuli between the listeners' response
                  and the layer's response to each stimulus. Listener response =
                  share of all listeners' trials on that stimulus answered with the
                  modelled category, among trials answered with either category of
                  the pair (pooled over listeners). Layer response = p_mod /
                  (p_mod + p_ref) from the stage-1 classifier. Stimuli are weighted by
                  how many human trials fell in the pair there (for /b/-/p/: all
                  trials, i.e. equal weights), so a stimulus where listeners hardly
                  ever chose either category counts little. Compares whole response
                  patterns; VOT dominates it.
  profile_cosine  cosine between the layer's cue-weight vector (signed β for VOT, f0,
                  closure) and the listeners' mean β vector (usable listeners, as in
                  the cue-weight plots). 1 = same cues in the same proportions and
                  directions, 0 = unrelated, -1 = opposite. Ignores overall size, so a
                  layer that uses f0 where humans use VOT scores low even if its
                  stimulus_r is high.

Uncertainty: listener bootstrap (resample listeners with replacement, recompute both
human quantities, compare with the fixed model): 95% percentile band. Model-side
variation (the dose's random token draws) is not in the band; the dose uses the mean
decision surface and the mean β over draws.

Ceiling: how well the listeners agree with themselves. Random split-halves of the
listeners (1000). For stimulus_r: r between the two halves, Spearman-Brown corrected
to the full group, square-rooted = the r a model identical to the true listener mean
would reach against the observed mean. For profile_cosine: mean cosine between the
two halves' mean β (no full-group correction exists; a conservative reference).

Layers whose classifier fails the accuracy gate (layer_quality.py for Korean;
English held-out balanced accuracy < 0.70 for the dose) get layer_ok = False.

    python human_similarity.py korean          --perception perception_data.txt
    python human_similarity.py korean_l2_dose  --perception perception_data.txt
writes results_<experiment>/human_similarity_by_layer.csv (does not import torch).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from human_weights import CUES, TASKS, load_perception, human_weights

STIM = ["vot", "f0", "closure"]
DOSE_GROUP = ["training", "n_tokens", "dose_label"]
L2_THRESHOLD = 0.70


# --------------------------------------------------------------------- statistics
def weighted_r(x, y, w):
    """Pearson r with non-negative weights; rows with w = 0 or NaN are ignored.
    x may be (n,) or (B, n) and w (n,) or (B, n): r per row."""
    x, y, w = np.atleast_2d(x), np.atleast_2d(y), np.atleast_2d(w)
    x, y, w = np.broadcast_arrays(x, y, w)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    w = np.where(ok, w, 0.0)
    x, y = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    sw = w.sum(1, keepdims=True)
    mx, my = (w * x).sum(1, keepdims=True) / sw, (w * y).sum(1, keepdims=True) / sw
    dx, dy = x - mx, y - my
    cov = (w * dx * dy).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt((w * dx * dx).sum(1) * (w * dy * dy).sum(1))
    return r


def cosine(a, b):
    """Cosine over the cues that are finite in both; a (..., k), b (k,)."""
    a = np.atleast_2d(a)
    ok = np.isfinite(a) & np.isfinite(b)
    a0, b0 = np.where(ok, a, 0.0), np.where(ok, b, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a0 * b0).sum(1) / np.sqrt((a0 ** 2).sum(1) * (b0 ** 2).sum(1))


# --------------------------------------------------------------------- human side
class Humans:
    """Per-listener counts per stimulus and per-listener β for one task and pair."""

    def __init__(self, trials, betas, task, pair, stimuli):
        ref, mod = TASKS[task]["pairs"][pair]
        self.ref, self.mod = ref, mod
        t = trials[trials["task"] == task]
        subs = sorted(t["sub"].unique())
        key = pd.MultiIndex.from_frame(stimuli[STIM])
        t = t.assign(is_mod=(t["category"] == mod).astype(int),
                     in_pair=t["category"].isin([ref, mod]).astype(int))
        g = t.groupby(["sub"] + STIM)[["is_mod", "in_pair"]].sum()
        self.n_mod = np.zeros((len(subs), len(key)))
        self.n_pair = np.zeros((len(subs), len(key)))
        for i, s in enumerate(subs):
            gs = g.loc[s].reindex(key, fill_value=0)
            self.n_mod[i], self.n_pair[i] = gs["is_mod"].to_numpy(), gs["in_pair"].to_numpy()
        missing = (self.n_pair.sum(0) == 0) & (t.groupby(STIM).size().reindex(key).fillna(0).to_numpy() == 0)
        if missing.any():
            raise ValueError(f"{missing.sum()} model stimuli have no human trials ({task})")
        b = betas[(betas["task"] == task) & (betas["pair"] == pair)].set_index("sub")
        usable = b["converged"] & ~b["separated"]
        self.beta = b.reindex(subs)[CUES].to_numpy(float)
        self.usable = usable.reindex(subs).fillna(False).to_numpy(bool)
        self.subs = subs

    def response(self, w):
        """w (B, S) listener weights -> pooled P(mod | pair) (B, n) and trial weights (B, n)."""
        nm, npair = w @ self.n_mod, w @ self.n_pair
        with np.errstate(invalid="ignore", divide="ignore"):
            return nm / npair, npair

    def mean_beta(self, w):
        """Weighted mean β over usable listeners, per cue over the listeners with a finite β."""
        w = w * self.usable
        fin = np.isfinite(self.beta)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (w @ np.where(fin, self.beta, 0.0)) / (w @ fin.astype(float))


def _weights_identity(n):
    return np.ones((1, n))


def _weights_bootstrap(n, n_boot, rng):
    idx = rng.integers(0, n, size=(n_boot, n))
    return np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float)


def _weights_splits(n, n_split, rng):
    a = np.zeros((n_split, n))
    for k in range(n_split):
        a[k, rng.permutation(n)[: n // 2]] = 1.0
    return a, 1.0 - a


def similarity(h, p_model, beta_model, n_boot, n_split, rng):
    """-> dict metric -> (value, lo, hi, ceiling) for one model response surface."""
    S = len(h.subs)
    W0 = _weights_identity(S)
    WB = _weights_bootstrap(S, n_boot, rng)
    resp0, w0 = h.response(W0)
    respB, wB = h.response(WB)
    out = {"stimulus_r": [weighted_r(resp0, p_model, w0)[0], *np.nanpercentile(
        weighted_r(respB, p_model, wB), [2.5, 97.5])]}
    out["profile_cosine"] = [cosine(h.mean_beta(W0), beta_model)[0], *np.nanpercentile(
        cosine(h.mean_beta(WB), beta_model), [2.5, 97.5])]
    return out


def ceilings(h, n_split, rng):
    A, B = _weights_splits(len(h.subs), n_split, rng)
    ra, wa = h.response(A)
    rb, wb = h.response(B)
    r_half = np.nanmean(weighted_r(ra, rb, wa + wb))
    sb = 2 * r_half / (1 + r_half)
    ba, bb = h.mean_beta(A), h.mean_beta(B)
    cos_half = np.nanmean([cosine(ba[k], bb[k])[0] for k in range(len(ba))])
    return {"stimulus_r": float(np.sqrt(max(sb, 0))), "profile_cosine": float(cos_half),
            "split_half_r": float(r_half)}


# --------------------------------------------------------------------- model side
def korean_inputs(folder, min_bal_acc=None):
    dec = pd.read_csv(folder / "stimulus_decisions_by_layer.csv")
    w = pd.read_csv(folder / "cue_weights_by_layer.csv")
    ok = {}
    try:
        from layer_quality import layer_quality
        q = layer_quality(folder / "sanity", min_bal_acc)
        ok = dict(zip(q["layer"], q["layer_status"] == "interpretable"))
    except (FileNotFoundError, ValueError) as e:
        print(f"WARNING: no layer accuracy ({e}); layer_ok left empty")
    rows = []
    for pair, (ref, mod) in TASKS["pu"]["pairs"].items():
        for layer, g in dec.groupby("layer"):
            pm, pr = g[f"p_{mod}"].to_numpy(), g[f"p_{ref}"].to_numpy()
            wl = w[(w["layer"] == layer) & (w["pair"] == pair)]
            rows.append(dict(condition=pair, layer=layer, stim=g[STIM].reset_index(drop=True),
                             p=pm / (pm + pr), beta=wl[CUES].to_numpy(float)[0],
                             layer_ok=ok.get(layer, np.nan)))
    return "pu", rows


def dose_inputs(folder):
    dec = pd.read_csv(folder / "dose_decisions_mean.csv")
    w = pd.read_csv(folder / "cue_weights_by_dose.csv")
    acc = pd.read_csv(folder / "dose_accuracy.csv")
    accm = acc.groupby(DOSE_GROUP + ["layer"])["english_test_bal_acc"].mean()
    wm = w.groupby(DOSE_GROUP + ["layer"])[CUES].mean()
    rows = []
    for key, g in dec.groupby(DOSE_GROUP + ["layer"]):
        *cond, layer = key
        rows.append(dict(condition=str(cond[2]), training=cond[0], n_tokens=int(cond[1]), layer=layer,
                         stim=g[STIM].reset_index(drop=True), p=g["p_p"].to_numpy(),
                         beta=wm.loc[key].to_numpy(float), layer_ok=bool(accm[key] >= L2_THRESHOLD)))
    return "pa", rows


def run(experiment, perception, n_boot=1000, n_split=1000, seed=0, results_root="."):
    folder = Path(results_root) / f"results_{experiment}"
    task, rows = dose_inputs(folder) if experiment.endswith("_dose") else korean_inputs(folder)
    trials = load_perception(perception)
    betas = human_weights(trials)
    pair_of = (lambda r: "voicing") if task == "pa" else (lambda r: r["condition"])
    humans, ceil, out = {}, {}, []
    for r in rows:
        pair = pair_of(r)
        stim = r["stim"].astype(int)
        if pair not in humans:
            humans[pair] = Humans(trials, betas, task, pair, stim)
            humans[pair].stim = stim
            ceil[pair] = ceilings(humans[pair], n_split, np.random.default_rng(seed + 1))
        h = humans[pair]
        p = pd.Series(r["p"], index=pd.MultiIndex.from_frame(stim)).reindex(
            pd.MultiIndex.from_frame(h.stim)).to_numpy()
        res = similarity(h, p, r["beta"], n_boot, n_split, np.random.default_rng(seed))
        for metric, (v, lo, hi) in res.items():
            out.append({"condition": r["condition"], "pair": pair, "modelled": h.mod, "reference": h.ref,
                        **({"training": r["training"], "n_tokens": r["n_tokens"]} if task == "pa" else {}),
                        "layer": r["layer"], "metric": metric, "value": v, "ci_lo": lo, "ci_hi": hi,
                        "ceiling": ceil[pair][metric], "layer_ok": r["layer_ok"],
                        "n_listeners": len(h.subs), "n_listeners_beta": int(h.usable.sum()),
                        "n_stimuli": int((np.isfinite(p) & (h.n_pair.sum(0) > 0)).sum())})
    df = pd.DataFrame(out)
    path = folder / "human_similarity_by_layer.csv"
    df.to_csv(path, index=False)
    for pair, c in ceil.items():
        print(f"{pair}: listener split-half r {c['split_half_r']:.3f} -> stimulus_r ceiling "
              f"{c['stimulus_r']:.3f}; split-half profile cosine {c['profile_cosine']:.3f}")
    return df, path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["korean", "korean_l2_dose"])
    ap.add_argument("--perception", required=True, help="trial-level perception file (human_weights.py)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-split", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    df, path = run(a.experiment, a.perception, a.n_boot, a.n_split, a.seed)
    show = df.pivot_table(index="layer", columns=["metric", "condition"], values="value", sort=False)
    print(show.round(2).to_string())
    print(f"wrote {path}")
