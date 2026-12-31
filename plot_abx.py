"""Plots for run_abx.py output.

    python plot_abx.py results_korean/abx [--title "Korean model, Seoul corpus"]

abx_by_layer.png             ABX score per layer: rows within-/across-speaker, columns any /
                             same following vowel; one line per pair, 95% speaker-bootstrap band,
                             chance (50%) dashed. Hollow markers: too few speakers (sparse).
distance_gap_by_layer.png    (between - within DTW distance) / sd of within distances.
distance_means_<matching>.png  mean within- vs between-category distance, per pair.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]     # fixed order, validated palette
MARKERS = ["o", "s", "^", "D"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COND = {"within": "within-speaker", "across": "across-speaker"}
MATCH = {"all": "any following vowel", "same_vowel": "same following vowel"}


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def _pair_label(r):
    return f"{r['cat_1']}–{r['cat_2']}"


def _end_labels(ax, items, min_gap=0.06):
    """items: [(x, y, text)]. Places the labels right of the line ends, pushed apart vertically
    so they never overlap (min_gap = fraction of the axis height)."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = min_gap * (hi - lo)
    items = sorted(items, key=lambda t: t[1])
    ys = [t[1] for t in items]
    for k in range(1, len(ys)):
        ys[k] = max(ys[k], ys[k - 1] + gap)
    shift = max(0.0, ys[-1] - (hi - gap / 2))
    ys = [y - shift for y in ys]
    for (x, y0, text), y in zip(items, ys):
        ax.annotate(text, (x, y0), xytext=(x + 0.35, y), textcoords="data", va="center",
                    fontsize=7, color=INK)


def _lines(axes, df, ycol, lo=None, hi=None, sparse=None, ref=None, ylabel=""):
    pairs = list(dict.fromkeys(df["pair"]))
    for i, cond in enumerate(COND):
        for j, match in enumerate(MATCH):
            ax = axes[i, j]
            _style(ax)
            if ref is not None:
                ax.axhline(ref, color=INK2, lw=1, ls="--", zorder=1)
            sub = df[(df["condition"] == cond) & (df["matching"] == match)]
            for k, p in enumerate(pairs):
                g = sub[sub["pair"] == p].sort_values("layer")
                if g.empty:
                    continue
                c, m = SERIES[k % len(SERIES)], MARKERS[k % len(MARKERS)]
                if lo is not None:
                    ax.fill_between(g["layer"], g[lo], g[hi], color=c, alpha=0.15, lw=0)
                ax.plot(g["layer"], g[ycol], color=c, lw=2, zorder=3)
                full = ~g[sparse] if sparse else pd.Series(True, index=g.index)
                ax.scatter(g["layer"][full], g[ycol][full], color=c, marker=m, s=28, zorder=4,
                           edgecolor="white", linewidth=1)
                ax.scatter(g["layer"][~full], g[ycol][~full], facecolor="white", edgecolor=c,
                           marker=m, s=28, zorder=4, linewidth=1.5)
            ax.set_xticks(range(0, int(df["layer"].max()) + 1, 2))
            ax.set_xlim(-0.5, df["layer"].max() + 3.2)
            if i == 0:
                ax.set_title(MATCH[match], fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"{COND[cond]}\n{ylabel}", fontsize=8, color=INK)
            if i == 1:
                ax.set_xlabel("layer (0 = transformer input)", fontsize=8, color=INK)
    for i, cond in enumerate(COND):          # after all panels share their final y-limits
        for j, match in enumerate(MATCH):
            sub = df[(df["condition"] == cond) & (df["matching"] == match)]
            ends = []
            for p in pairs:
                g = sub[sub["pair"] == p].sort_values("layer")
                if len(g):
                    ends.append((g["layer"].iloc[-1], g[ycol].iloc[-1], _pair_label(g.iloc[-1])))
            _end_labels(axes[i, j], ends)
    handles = [plt.Line2D([], [], color=SERIES[k % 4], marker=MARKERS[k % 4], lw=2,
                          label=_pair_label(df[df["pair"] == p].iloc[0]))
               for k, p in enumerate(pairs)]
    return handles


def main(a):
    d = Path(a.folder)
    title = a.title or d.parent.name
    abx = pd.read_csv(d / "abx_by_layer.csv")
    for col in ("abx", "ci_lo", "ci_hi"):
        abx[col] = 100 * abx[col]

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True, sharey=True)
    h = _lines(axes, abx, "abx", "ci_lo", "ci_hi", "sparse", ref=50, ylabel="ABX accuracy (%)")
    fig.legend(handles=h, loc="upper center", ncol=len(h), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.945))
    fig.suptitle(f"ABX discrimination of category pairs by layer: {title}", fontsize=11, color=INK)
    n_min = int(abx["n_speakers_min_dir"].min())
    fig.text(0.01, 0.01, "Frame sequences (stop + 40 ms vowel), DTW, angular frame distance. "
             "Band: 95% bootstrap over speakers (resampled as A/B and as X speakers). Dashed: chance (50%). Hollow marker: fewer speakers "
             f"than the minimum in one direction (fewest here: {n_min}).",
             fontsize=7, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.915))
    for ext in ("png", "pdf"):
        fig.savefig(d / f"abx_by_layer.{ext}", dpi=200)
    plt.close(fig)

    gap = pd.read_csv(d / "distance_by_layer.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True, sharey=True)
    h = _lines(axes, gap, "gap_sd", ref=0, ylabel="separation (SD units)")
    fig.legend(handles=h, loc="upper center", ncol=len(h), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.945))
    fig.suptitle(f"Between- minus within-category DTW distance by layer: {title}",
                 fontsize=11, color=INK)
    fig.text(0.01, 0.01, "(mean between-category distance − mean within-category distance) / SD "
             "of within-category distances. 0 = no separation.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.915))
    for ext in ("png", "pdf"):
        fig.savefig(d / f"distance_gap_by_layer.{ext}", dpi=200)
    plt.close(fig)

    pairs = list(dict.fromkeys(gap["pair"]))
    for match in MATCH:
        fig, axes = plt.subplots(2, len(pairs), figsize=(3.2 * len(pairs) + 0.6, 6), sharex=True,
                                 sharey=True, squeeze=False)
        for i, cond in enumerate(COND):
            for j, p in enumerate(pairs):
                ax = axes[i, j]
                _style(ax)
                g = gap[(gap["pair"] == p) & (gap["condition"] == cond)
                        & (gap["matching"] == match)].sort_values("layer")
                for k, (col, lab) in enumerate((("between_mean", "between categories"),
                                                ("within_mean", "within category"))):
                    ax.plot(g["layer"], g[col], color=SERIES[k], lw=2, marker=MARKERS[k],
                            ms=4, label=lab)
                if i == 0:
                    ax.set_title(_pair_label(g.iloc[0]) if len(g) else p, fontsize=9, color=INK)
                if j == 0:
                    ax.set_ylabel(f"{COND[cond]}\nmean DTW distance", fontsize=8, color=INK)
                if i == 1:
                    ax.set_xlabel("layer", fontsize=8, color=INK)
        hh, ll = axes[0, 0].get_legend_handles_labels()
        fig.legend(hh, ll, loc="upper center", ncol=2, frameon=False, fontsize=8,
                   bbox_to_anchor=(0.5, 0.94))
        fig.suptitle(f"Mean token distance within vs between categories ({MATCH[match]}): {title}",
                     fontsize=10, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        for ext in ("png", "pdf"):
            fig.savefig(d / f"distance_means_{match}.{ext}", dpi=200)
        plt.close(fig)
    print(f"plots written to {d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--title", default=None)
    main(ap.parse_args())
