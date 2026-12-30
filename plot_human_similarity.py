"""Plot human_similarity_by_layer.csv (human_similarity.py): how much each layer responds
like the human listeners.

    python plot_human_similarity.py results_korean          # columns = Korean pairs
    python plot_human_similarity.py results_korean_l2_dose  # columns = doses (English tokens)

Rows: stimulus_r (per-stimulus response correlation) and profile_cosine (cue-weight
profile similarity). Line = value, band = 95% listener bootstrap, dashed grey = listener
ceiling (split-half). Layers whose classifier fails the accuracy gate are hatched and
drawn as a faint dashed grey line without a band (the value exists, but that classifier does
not separate the categories on held-out speakers). Writes human_similarity_by_layer.png/.pdf into the folder.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_cue_weights import GRID, PAIR_TITLES, TEXT, TEXT_2

LINE = "#257de0"
CEIL = "#8c8c8c"
ROWS = {"stimulus_r": "response correlation\n(r over 147 stimuli)",
        "profile_cosine": "cue-weight profile\n(cosine of β vectors)"}
TITLES = {"korean": "L1: Korean HuBERT layers vs Korean listeners on Korean /pu/",
          "korean_l2_dose": "L2: Korean HuBERT layers vs Korean listeners on English /pa/, by English tokens learned"}


def dose_title(n, label):
    if n == 0:
        return "0 English tokens\n(Korean categories)"
    return f"all English tokens\n({label[5:-1]})" if label.startswith("all (") else f"{n} English tokens"


def columns(df):
    if "n_tokens" in df:
        keys = df[["n_tokens", "condition"]].drop_duplicates().sort_values("n_tokens")
        return [(c, dose_title(n, c)) for n, c in keys.itertuples(index=False)]
    return [(c, PAIR_TITLES.get(c, c).split("  (")[0] + f"\nP({m} | {m} or {r})")
            for c, m, r in df[["condition", "modelled", "reference"]].drop_duplicates().itertuples(index=False)]


def plot(folder, out=None):
    folder = Path(folder)
    df = pd.read_csv(folder / "human_similarity_by_layer.csv")
    cols = columns(df)
    layers = sorted(df["layer"].unique())
    lo = min(0.0, np.floor(df["ci_lo"].min() * 10) / 10)
    fig, axes = plt.subplots(2, len(cols), figsize=(2.9 * len(cols) + 0.9, 6.2), sharex=True,
                             sharey=True, squeeze=False)
    for i, metric in enumerate(ROWS):
        for j, (cond, title) in enumerate(cols):
            ax = axes[i, j]
            g = df[(df["metric"] == metric) & (df["condition"] == cond)].set_index("layer").reindex(layers)
            bad = (g["layer_ok"] == False).to_numpy()  # noqa: E712  (NaN = unchecked -> drawn)
            for l, b in zip(layers, bad):
                if b:
                    ax.axvspan(l - 0.5, l + 0.5, facecolor="#f5f5f5", edgecolor="#cccccc",
                               hatch="////", linewidth=0, zorder=0)
            v = np.where(bad, np.nan, g["value"])
            if bad.any():                      # below the gate: faint dashed line, no band
                ghost = g["value"].to_numpy(float)
                keep = bad | np.r_[bad[1:], False] | np.r_[False, bad[:-1]]
                ax.plot(layers, np.where(keep, ghost, np.nan), color=CEIL, lw=1.1, ls=(0, (3, 2)),
                        marker="o", ms=3.2, mfc="white", mec=CEIL, mew=0.9, zorder=2)
            ax.fill_between(layers, np.where(bad, np.nan, g["ci_lo"]), np.where(bad, np.nan, g["ci_hi"]),
                            color=LINE, alpha=0.18, lw=0, zorder=2)
            ax.plot(layers, v, color=LINE, marker="o", lw=1.8, ms=4.5, mec="white", mew=0.8, zorder=3)
            ax.axhline(g["ceiling"].iloc[0], color=CEIL, lw=1.2, ls="--", zorder=1)
            ax.axhline(0, color=TEXT_2, lw=0.6, zorder=1)
            if bad.all():
                ax.text(0.5, 0.06, "below the accuracy gate\nat every layer", transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=7.5, color=TEXT_2,
                        bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9))
            if j == len(cols) - 1:
                ax.text(layers[-1] + 0.6, g["ceiling"].iloc[0], "listener\nceiling", fontsize=7,
                        color=TEXT_2, va="center", ha="left", clip_on=False)
            if i == 0:
                ax.set_title(title, fontsize=9, color=TEXT, loc="left")
            if j == 0:
                ax.set_ylabel(ROWS[metric], fontsize=9, color=TEXT_2)
            if i == 1:
                ax.set_xlabel("HuBERT layer", fontsize=9, color=TEXT_2)
            ax.set_xticks(layers[::2])
            ax.set_xlim(layers[0] - 0.5, layers[-1] + 0.5)
            ax.set_ylim(lo, 1.05)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(colors=TEXT_2, labelsize=7.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
    exp = folder.name.replace("results_", "")
    n = df["n_listeners"].iloc[0]
    fig.suptitle(TITLES.get(exp, exp), fontsize=11.5, color=TEXT, x=0.01, ha="left")
    gate = ("English held-out balanced accuracy < 0.70" if "n_tokens" in df
            else "held-out balanced accuracy below chance + 0.20")
    fig.text(0.01, 0.005,
             f"Listeners: n = {n}. Response correlation: Pearson r between the listeners' pooled response share and "
             f"the layer's probability per stimulus,\nweighted by the listeners' trials in the pair. Profile: cosine "
             f"between the layer's (VOT, f0, closure) β and the listeners' mean β.\nBand: 95% bootstrap over listeners. "
             f"Dashed: listener split-half ceiling. Hatched, faint grey line: {gate}.",
             fontsize=7.3, color=TEXT_2, va="bottom")
    fig.tight_layout(rect=(0, 0.08, 0.97, 0.95))
    out = Path(out) if out else folder / "human_similarity_by_layer.png"
    fig.savefig(out, dpi=170)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    plot(a.folder, a.out)
