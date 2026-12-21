"""Which layers can be interpreted as 'listeners'?

A layer's cue weights only mean something if that layer's classifier actually
separates the categories on held-out speakers. For a layer at or near chance the
GLM betas describe noise. This module reads the per-layer held-out accuracy table
written by sanity_check.py (heldout_by_layer.csv) and labels every layer:

    interpretable        balanced accuracy >= threshold
    not_interpretable    below the threshold
    unchecked            no accuracy available for this layer

Balanced accuracy (mean per-class recall) is used because a classifier that always
answers "lenis" scores only 1/K on it, however skewed the classes are.

Threshold: chance + margin (default margin 0.20: 0.53 for the 3-way Korean
contrast, 0.70 for English p/b), or an explicit --min-bal-acc. This is a
convention, not a statistical test; set it to what you consider "clearly above
chance". The vowel-only baseline (what the following vowel alone predicts) is
carried along so you can see whether a layer beats it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MARGIN = 0.20
ACCURACY_FILE = "heldout_by_layer.csv"


def find_accuracy_csv(path):
    """A csv file, or a folder containing exactly one heldout_by_layer.csv."""
    p = Path(path)
    if p.is_dir():
        hits = sorted(p.rglob(ACCURACY_FILE))
        if not hits:
            raise FileNotFoundError(f"no {ACCURACY_FILE} under {p}; run sanity_check.py first")
        if len(hits) > 1:
            raise ValueError(f"several {ACCURACY_FILE} under {p}: {[str(h) for h in hits]}; "
                             "pass the file you mean")
        return hits[0]
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def layer_quality(accuracy_path, min_bal_acc=None, margin=DEFAULT_MARGIN):
    acc = pd.read_csv(find_accuracy_csv(accuracy_path))
    if not {"layer", "bal_acc"} <= set(acc.columns):
        raise ValueError(f"{accuracy_path} needs columns 'layer' and 'bal_acc'")
    if "chance_level" in acc:
        chance = float(acc["chance_level"].iloc[0])
    else:                                       # infer K from the recall_<class> columns
        chance = 1 / max(2, sum(c.startswith("recall_") for c in acc.columns))
    threshold = float(min_bal_acc) if min_bal_acc is not None else chance + margin

    q = acc[["layer", "bal_acc"]].copy()
    q["chance_level"] = chance
    q["threshold"] = threshold
    if "vowel_only_bal_acc" in acc:
        q["vowel_only_bal_acc"] = acc["vowel_only_bal_acc"]
    q["layer_status"] = np.where(q["bal_acc"] >= threshold, "interpretable", "not_interpretable")
    return q


def attach_quality(weights, quality):
    """Add layer_bal_acc / layer_threshold / chance_level / layer_status to a
    long weights table (one row per layer x pair, or layer x class)."""
    q = quality.rename(columns={"bal_acc": "layer_bal_acc", "threshold": "layer_threshold"})
    out = weights.drop(columns=[c for c in q.columns if c != "layer" and c in weights.columns]) \
                 .merge(q, on="layer", how="left")
    out["layer_status"] = out["layer_status"].fillna("unchecked")
    return out


def describe(quality):
    thr, chance = quality["threshold"].iloc[0], quality["chance_level"].iloc[0]
    ok = quality.loc[quality["layer_status"] == "interpretable", "layer"].tolist()
    bad = quality.loc[quality["layer_status"] == "not_interpretable", "layer"].tolist()
    lines = [f"layer interpretability: held-out balanced accuracy >= {thr:.2f} "
             f"(chance {chance:.2f})",
             f"  interpretable:     {ok if ok else 'none'}",
             f"  not interpretable: {bad if bad else 'none'}"]
    if "vowel_only_bal_acc" in quality:
        v = quality["vowel_only_bal_acc"].iloc[0]
        beat = quality.loc[quality["bal_acc"] > v, "layer"].tolist()
        lines.append(f"  vowel-only baseline {v:.2f}; layers above it: {beat if beat else 'none'}")
    return "\n".join(lines)
