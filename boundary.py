"""Where is the category boundary, how sharp is it, and does the cue move the decision at all?

The cue weights (betas) are in z-scored, log-odds units and mix two things: how much a cue
matters, and how decisive the listener is. This module restates each fitted GLM in the units
of the stimuli, so layers and human listeners can be compared directly and a beta can be
read as a statement about milliseconds or Hz.

For every layer (or listener), pair and cue it reports

  boundary       the cue value at which P(modelled category) = 0.5, with the OTHER cues at
                 their average value (z = 0). boundary = mean - sd * intercept / beta.
                 Only meaningful if it lies inside the stimulus range (boundary_in_range);
                 a boundary far outside means the cue alone never flips the decision.
  slope          logit_per_unit = beta / sd   (log-odds per ms or Hz)
                 p_per_unit     = beta / (4 sd)  (change in probability per ms or Hz,
                                  measured at the boundary, where the curve is steepest)
  p_low, p_high  the observed P(modelled category) at the lowest and the highest value of
                 the cue, averaged over every combination of the other cues (weighted by
                 pair mass for the layers). Taken from the decisions themselves, not from
                 the GLM, so a poor linear fit cannot hide a flat or a saturated response.
  p_range        p_high - p_low: how far the decision moves across the cue's whole range.
                 ~0 = the cue is irrelevant here, whatever its beta says.
  grid_p_min/max the lowest and highest P over the whole stimulus grid.

Orientation: always P(modelled category | reference or modelled), the same quantity the GLM
fits (see config.PAIRS / the 'modelled' column).

This module does not import config or torch. Command line (no GPU needed):
    python boundary.py results_korean            # reads stimulus_decisions_by_layer.csv and
                                                 # cue_weights_by_layer.csv, writes boundary_summary.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CUES = ["vot", "f0", "closure"]
UNITS = {"vot": "ms", "f0": "Hz", "closure": "ms"}


def scaling_from_stimuli(stim, cues=CUES):
    """Mean, sd and range of each cue over the stimulus set, recovered from the raw column
    and its z-scored column (so the exact standardisation that was used is the one reused).
    A cue whose z column is NaN (not manipulated) is left out."""
    out = {}
    for c in cues:
        z, x = stim[c + "_z"].astype(float), stim[c].astype(float)
        if z.isna().all() or z.max() - z.min() == 0:
            continue
        sd = (x.max() - x.min()) / (z.max() - z.min())
        out[c] = dict(mean=float((x - sd * z).mean()), sd=float(sd),
                      min=float(x.min()), max=float(x.max()))
    return out


def boundary_from_beta(mean, sd, intercept, beta):
    """Cue value where the fitted log-odds is 0, other cues at their mean (z = 0)."""
    if not (np.isfinite(beta) and np.isfinite(intercept)) or beta == 0:
        return np.nan
    return mean - sd * intercept / beta


def slopes(sd, beta):
    """(log-odds per unit, probability per unit at the boundary)."""
    if not np.isfinite(beta):
        return np.nan, np.nan
    return beta / sd, beta / (4 * sd)


def _p_at(x, y, w, value):
    m = (x == value)
    wt = w[m].sum()
    return float((y[m] * w[m]).sum() / wt) if wt > 0 else np.nan


def model_boundaries(weights, decisions, cues=CUES):
    """One row per (layer, pair, cue).
    weights:   cue_weights_by_layer.csv (layer, pair, reference, modelled, vot, f0, closure, intercept)
    decisions: stimulus_decisions_by_layer.csv (one row per stimulus and layer, raw cues,
               <cue>_z and p_<class> columns, including p_<reference> and p_<modelled>)."""
    rows = []
    for layer, g in decisions.groupby("layer"):
        scal = scaling_from_stimuli(g, cues)
        for _, w in weights[weights["layer"] == layer].iterrows():
            pr, pm = g[f"p_{w['reference']}"].to_numpy(float), g[f"p_{w['modelled']}"].to_numpy(float)
            mass = pr + pm
            ok = mass > 1e-9
            y = np.divide(pm, mass, out=np.full_like(mass, np.nan), where=ok)
            for c in cues:
                if c not in scal:
                    continue
                s, b = scal[c], float(w[c])
                x = g[c].to_numpy(float)
                bnd = boundary_from_beta(s["mean"], s["sd"], float(w["intercept"]), b)
                lo, hi = _p_at(x[ok], y[ok], mass[ok], s["min"]), _p_at(x[ok], y[ok], mass[ok], s["max"])
                lpu, ppu = slopes(s["sd"], b)
                rows.append(dict(
                    layer=layer, pair=w["pair"], reference=w["reference"], modelled=w["modelled"],
                    cue=c, unit=UNITS[c], beta=b, boundary=bnd,
                    boundary_in_range=bool(np.isfinite(bnd) and s["min"] <= bnd <= s["max"]),
                    stim_min=s["min"], stim_max=s["max"],
                    slope_logit_per_unit=lpu, p_per_unit=ppu,
                    p_low=lo, p_high=hi, p_range=hi - lo,
                    grid_p_min=float(np.nanmin(y)) if ok.any() else np.nan,
                    grid_p_max=float(np.nanmax(y)) if ok.any() else np.nan))
    return pd.DataFrame(rows)


def main(args):
    d = Path(args.folder)
    dec = pd.read_csv(d / "stimulus_decisions_by_layer.csv")
    wts = pd.read_csv(d / "cue_weights_by_layer.csv")
    out = model_boundaries(wts, dec)
    path = Path(args.out) if args.out else d / "boundary_summary.csv"
    out.to_csv(path, index=False)
    print(f"{len(out)} rows -> {path}")
    show = out[out["layer"] == out["layer"].max()]
    print(f"\nlast layer ({show['layer'].iloc[0]}):")
    print(show[["pair", "cue", "boundary", "unit", "boundary_in_range", "p_low", "p_high", "p_range"]]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="a results_<experiment> folder from run_pipeline.py")
    ap.add_argument("-o", "--out", default=None)
    main(ap.parse_args())
