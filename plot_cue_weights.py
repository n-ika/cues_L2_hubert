"""Plot cue weights (GLM betas) across HuBERT layers.

x = layer, y = beta, one line per cue (VOT, f0, closure), one panel per
contrast pair (3 panels for the Korean preset, 1 for TIMIT). Reads the long
table written by run_pipeline.py, so it works for either preset.

Usage:
    python plot_cue_weights.py results/cue_weights_by_layer.csv [-o cue_weights.png]
        [--absolute]  # plot |beta| (magnitude of reliance, ignoring direction)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Validated categorical slots 1-3 (CVD-safe across all pairs); markers give a
# second, non-colour encoding.
CUE_STYLE = {
    "vot":     dict(color="#257de0", marker="o", label="VOT"),
    "f0":      dict(color="#f47230", marker="s", label="f0"),
    "closure": dict(color="#00b894", marker="^", label="Closure"),
}
TEXT, TEXT_2, GRID = "#1a1a1a", "#6b6b6b", "#e7e7e7"

PAIR_TITLES = {
    "for_len": "Fortis / Lenis  (β for P(lenis))",
    "for_asp": "Aspirated / Fortis  (β for P(fortis))",
    "len_asp": "Aspirated / Lenis  (β for P(lenis))",
    "voicing": "/b/ – /p/  (β for P(p))",
}


def plot(weights, absolute=False):
    cues = [c for c in CUE_STYLE if c in weights.columns]
    pairs = list(dict.fromkeys(weights["pair"]))          # keep file order
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.2 * len(pairs) + 0.6, 3.6),
                             sharey=True, squeeze=False)
    axes = axes[0]
    label_ends = []

    for ax, pair in zip(axes, pairs):
        g = weights[weights["pair"] == pair].sort_values("layer")
        ax.axhline(0, color=TEXT_2, lw=0.8, ls="--", zorder=1)
        ends = {}
        for cue in cues:
            st = CUE_STYLE[cue]
            y = g[cue].abs() if absolute else g[cue]
            ax.plot(g["layer"], y, color=st["color"], marker=st["marker"],
                    lw=2, ms=6, mec="white", mew=1, zorder=3, label=st["label"])
            ends[cue] = y.iloc[-1]
        label_ends.append((ax, g["layer"].iloc[-1], ends))
        if "converged" in g and not g["converged"].all():
            bad = g.loc[~g["converged"], "layer"].tolist()
            ax.text(0.01, 0.02, f"not converged: layers {bad}", transform=ax.transAxes,
                    fontsize=7.5, color=TEXT_2)

        ax.set_title(PAIR_TITLES.get(pair, pair), fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("HuBERT layer", color=TEXT_2)
        ax.set_xticks(sorted(g["layer"].unique()))
        ax.set_xlim(g["layer"].min() - 0.5, g["layer"].max() + 1.8)   # room for labels
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT_2, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)

    # direct labels at line ends (identity not by colour alone), nudged apart
    # so near-equal end values don't overlap
    lo, hi = axes[0].get_ylim()
    gap = 0.07 * (hi - lo)
    for ax, x_end, ends in label_ends:
        order = sorted(ends, key=ends.get)
        ys = [ends[c] for c in order]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + gap)
        shift = (sum(ends.values()) - sum(ys)) / len(ys)   # keep the group centred
        for cue, y in zip(order, ys):
            ax.annotate(CUE_STYLE[cue]["label"], (x_end, y + shift), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8.5, color=TEXT)

    axes[0].set_ylabel("|β| (z-scored cues)" if absolute else "β (z-scored cues)",
                       color=TEXT_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(cues), frameon=False,
               fontsize=9, bbox_to_anchor=(1, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def main(args):
    weights = pd.read_csv(args.csv)
    missing = {"layer", "pair"} - set(weights.columns)
    if missing:
        raise ValueError(f"{args.csv} lacks {missing}; pass cue_weights_by_layer.csv "
                         "(the long table), not the _wide one")
    out = Path(args.out) if args.out else Path(args.csv).with_name(
        "cue_weights_by_layer" + ("_abs" if args.absolute else "") + ".png")
    fig = plot(weights, absolute=args.absolute)
    fig.savefig(out, dpi=200, facecolor="white")
    if out.suffix != ".pdf":
        fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"saved {out} (+ .pdf)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="cue_weights_by_layer.csv from run_pipeline.py")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--absolute", action="store_true", help="plot |beta|")
    main(ap.parse_args())
