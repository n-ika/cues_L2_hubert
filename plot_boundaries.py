"""Plot where each layer puts the category boundary, and how far each cue moves the decision.

Reads boundary_summary.csv (boundary.py / run_pipeline.py) and writes two figures next to it:

  boundaries_by_layer.png   one panel per cue (rows) and pair (columns): the cue value at which
                            the layer's P(modelled category) crosses 0.5, in ms or Hz, with the
                            other cues at their average. Grey band = the range of stimuli:
                            a boundary outside it means this cue alone never flips the layer's
                            decision (hollow marker, clipped to the panel edge with an arrow).
                            Humans: median and inter-quartile range over listeners.
  cue_range_by_layer.png    one panel per pair, one line per cue: how much P(modelled category)
                            changes from the lowest to the highest cue value, averaged over the
                            other cues (P at highest - P at lowest; 0 = the cue does nothing).
                            Humans: mean +- SD over listeners.

Layers whose held-out accuracy is below the threshold are hatched and not drawn (as in
plot_cue_weights.py).

Usage:
    python plot_boundaries.py results_korean/boundary_summary.csv
        [--human results_human/human_boundaries_by_subject.csv]
        [--layer-accuracy results_korean/sanity] [--title "..."] [--show-uninterpretable]
"""
import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_cue_weights import CUE_STYLE, GRID, PAIR_TITLES, TEXT, TEXT_2, _status_by_layer

BOUNDARY_TITLES = {
    "for_len": "Fortis / Lenis  (boundary of P(lenis) = .5)",
    "for_asp": "Aspirated / Fortis  (boundary of P(fortis) = .5)",
    "len_asp": "Aspirated / Lenis  (boundary of P(lenis) = .5)",
    "voicing": "/b/ – /p/  (boundary of P(p) = .5)",
}


def _hatch(ax, g, bad):
    for layer in g["layer"][bad]:
        ax.axvspan(layer - 0.5, layer + 0.5, facecolor="#f5f5f5", edgecolor="#cccccc",
                   hatch="////", linewidth=0, zorder=0)


def _style(ax, layers):
    ax.set_xticks(layers)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_2, labelsize=7.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _usable(h):
    return h[h["usable"]] if "usable" in h else h


def _finish(fig, title, note):
    if note:
        fig.text(0.01, 0.005, note, fontsize=7.5, color=TEXT_2, ha="left", va="bottom")
    if title:
        fig.suptitle(textwrap.fill(title, max(30, int(fig.get_figwidth() * 11))), x=0.01, y=0.995,
                     ha="left", va="top", fontsize=10, color=TEXT)


def _gate_note(b, show):
    if "layer_status" in b and (b["layer_status"] == "not_interpretable").any() \
            and "layer_threshold" in b:
        thr = b["layer_threshold"].dropna().iloc[0]
        ch = b["chance_level"].dropna().iloc[0] if "chance_level" in b else float("nan")
        return (f"Hatched layers: held-out balanced accuracy below {thr:.2f} (chance {ch:.2f}); "
                "not interpretable, not drawn" + (" (grey = shown for reference)." if show else "."))
    if "layer_status" not in b or (b["layer_status"] == "unchecked").any():
        return "Layer accuracy not checked: pass --layer-accuracy to mark uninterpretable layers."
    return None


def plot_boundaries(b, human=None, title=None, show_uninterpretable=False):
    cues = [c for c in CUE_STYLE if c in set(b["cue"])]
    pairs = list(dict.fromkeys(b["pair"]))
    fig, axes = plt.subplots(len(cues), len(pairs), sharex=True, squeeze=False,
                             figsize=(max(3.9 * len(pairs) + 0.8, 8.0), 2.55 * len(cues) + 1.0))
    n_h = {}
    for i, cue in enumerate(cues):
        for j, pair in enumerate(pairs):
            ax = axes[i, j]
            g = b[(b["pair"] == pair) & (b["cue"] == cue)].sort_values("layer")
            if g.empty:
                ax.axis("off")
                continue
            lo, hi = g["stim_min"].iloc[0], g["stim_max"].iloc[0]
            pad = 0.45 * (hi - lo)
            ylo, yhi = lo - pad, hi + pad
            status = _status_by_layer(g)
            bad = (g["layer"].map(status) == "not_interpretable").to_numpy()
            _hatch(ax, g, bad)
            ax.axhspan(lo, hi, color="#000000", alpha=0.06, lw=0, zorder=1)
            ax.axhline(lo, color="#bbbbbb", lw=0.6, zorder=1)
            ax.axhline(hi, color="#bbbbbb", lw=0.6, zorder=1)
            xlim = (g["layer"].min() - 0.5, g["layer"].max() + 0.5)
            col = CUE_STYLE[cue]["color"]

            if human is not None:
                h = _usable(human[(human["pair"] == pair) & (human["cue"] == cue)])
                v = h["boundary"].dropna()
                if len(v):
                    q1, med, q3 = v.quantile(.25), v.median(), v.quantile(.75)
                    ax.axhspan(max(q1, ylo), min(q3, yhi), color=col, alpha=0.13, lw=0, zorder=1)
                    if ylo <= med <= yhi:
                        ax.hlines(med, *xlim, color=col, lw=1.6, ls=(0, (1.5, 2)), zorder=2)
                    n_h[(pair, cue)] = (int(h["boundary_in_range"].sum()), len(h))

            def draw(sub, color, alpha=1.0):
                x, y = sub["layer"].to_numpy(), sub["boundary"].to_numpy(float)
                inside = sub["boundary_in_range"].to_numpy(bool)
                yc = np.clip(y, ylo, yhi)
                clipped = np.isfinite(y) & ((y < ylo) | (y > yhi))
                ax.scatter(x[inside], yc[inside], s=34, color=color, ec="white", lw=0.8,
                           zorder=3, alpha=alpha)
                near = ~inside & ~clipped & np.isfinite(y)          # outside the stimulus range
                ax.scatter(x[near], yc[near], s=34, facecolor="white", edgecolor=color, lw=1.3,
                           zorder=3, alpha=alpha)
                for xi, yi, yo in zip(x[clipped], yc[clipped], y[clipped]):
                    ax.scatter([xi], [yi], marker="^" if yo > yhi else "v", s=26,
                               facecolor="white", edgecolor=color, lw=1.1, zorder=3, alpha=alpha)

            if show_uninterpretable and bad.any():
                draw(g[bad], "#b5b5b5")
            draw(g[~bad], col)
            ax.set_ylim(ylo, yhi)
            ax.set_xlim(*xlim)
            _style(ax, sorted(g["layer"].unique()))
            if j == 0:
                ax.set_ylabel(f"{CUE_STYLE[cue]['label']} boundary ({g['unit'].iloc[0]})",
                              color=TEXT_2, fontsize=9)
            if i == 0:
                ax.set_title(BOUNDARY_TITLES.get(pair, pair), fontsize=9.5, color=TEXT, loc="left")
            if i == len(cues) - 1:
                ax.set_xlabel("HuBERT layer", color=TEXT_2, fontsize=9)
            if (pair, cue) in n_h:
                k, n = n_h[(pair, cue)]
                ax.text(0.99, 0.97, f"humans: boundary in range for {k}/{n}", transform=ax.transAxes,
                        fontsize=7, color=TEXT_2, ha="right", va="top")

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=TEXT_2, mec="white", label="boundary inside stimulus range"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=TEXT_2, label="outside the range"),
               Line2D([], [], marker="^", ls="", mfc="white", mec=TEXT_2, label="far outside (clipped)")]
    if human is not None:
        handles.append(Line2D([], [], color=TEXT_2, lw=1.6, ls=(0, (1.5, 2)), label="humans: median, IQR band"))
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=False, fontsize=8,
               bbox_to_anchor=(1, 0.965 if title else 1.0))
    note = _gate_note(b, show_uninterpretable)
    _finish(fig, title, note)
    fig.tight_layout(rect=(0, 0.035 if note else 0, 1, 0.91 if title else 0.95))
    return fig


def plot_range(b, human=None, title=None, show_uninterpretable=False):
    cues = [c for c in CUE_STYLE if c in set(b["cue"])]
    pairs = list(dict.fromkeys(b["pair"]))
    fig, axes = plt.subplots(1, len(pairs), sharey=True, squeeze=False,
                             figsize=(max(4.2 * len(pairs) + 0.6, 8.0), 3.9))
    axes = axes[0]
    n_h = 0
    for ax, pair in zip(axes, pairs):
        g0 = b[b["pair"] == pair]
        layers_df = g0.drop_duplicates("layer").sort_values("layer")
        status = _status_by_layer(layers_df)
        bad = (layers_df["layer"].map(status) == "not_interpretable").to_numpy()
        _hatch(ax, layers_df, bad)
        ax.axhline(0, color=TEXT_2, lw=0.8, ls="--", zorder=1)
        xlim = (layers_df["layer"].min() - 0.5, layers_df["layer"].max() + 0.5)
        for cue in cues:
            st = CUE_STYLE[cue]
            g = g0[g0["cue"] == cue].sort_values("layer")
            if g.empty:
                continue
            gbad = g["layer"].map(status).eq("not_interpretable").to_numpy()
            y = g["p_range"]
            if human is not None:
                h = _usable(human[(human["pair"] == pair) & (human["cue"] == cue)]).dropna(subset=["p_range"])
                if len(h):
                    m, sd = h["p_range"].mean(), h["p_range"].std(ddof=1)
                    ax.axhspan(m - sd, m + sd, color=st["color"], alpha=0.13, lw=0, zorder=1)
                    ax.hlines(m, *xlim, color=st["color"], lw=1.6, ls=(0, (1.5, 2)), zorder=2)
                    n_h = max(n_h, len(h))
            if show_uninterpretable and gbad.any():
                ax.plot(g["layer"], y, color="#b5b5b5", lw=1.2, ls="--", zorder=2)
            ax.plot(g["layer"], y.where(~gbad), color=st["color"], marker=st["marker"], lw=2, ms=6,
                    mec="white", mew=1, zorder=3, label=st["label"])
        ax.set_title(PAIR_TITLES.get(pair, pair).replace("β for", "response:"), fontsize=10,
                     color=TEXT, loc="left")
        ax.set_xlabel("HuBERT layer", color=TEXT_2)
        ax.set_xlim(*xlim)
        _style(ax, sorted(layers_df["layer"].unique()))
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].set_ylabel("change in P(modelled category),\nlowest → highest cue value", color=TEXT_2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    if n_h:
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], color=TEXT_2, lw=1.6, ls=(0, (1.5, 2))))
        labels.append(f"human listeners (mean ± SD, n={n_h}); lines = layers")
    fig.legend(handles, labels, loc="upper right", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(1, 0.93 if title else 1.0))
    note = _gate_note(b, show_uninterpretable)
    _finish(fig, title, note)
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 0.84 if title else 0.93))
    return fig


def main(args):
    b = pd.read_csv(args.csv)
    if args.layer_accuracy:
        from layer_quality import attach_quality, describe, layer_quality
        q = layer_quality(args.layer_accuracy, args.min_bal_acc, args.margin)
        b = attach_quality(b, q)
        print(describe(q))
    human = pd.read_csv(args.human, dtype={"sub": str}) if args.human else None
    if human is not None and not set(human["pair"]) & set(b["pair"]):
        raise ValueError(f"{args.human} has pairs {sorted(set(human['pair']))}, none in {args.csv} "
                         f"({sorted(set(b['pair']))}): wrong preset?")
    folder = Path(args.csv).parent
    sfx = "_human" if human is not None else ""
    for name, fn in (("boundaries_by_layer", plot_boundaries), ("cue_range_by_layer", plot_range)):
        fig = fn(b, human=human, title=args.title, show_uninterpretable=args.show_uninterpretable)
        out = folder / f"{name}{sfx}.png"
        fig.savefig(out, dpi=200, facecolor="white")
        fig.savefig(out.with_suffix(".pdf"), facecolor="white")
        plt.close(fig)
        print(f"saved {out} (+ .pdf)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="boundary_summary.csv")
    ap.add_argument("--human", default=None, help="human_boundaries_by_subject.csv from human_weights.py")
    ap.add_argument("--layer-accuracy", default=None,
                    help="heldout_by_layer.csv from sanity_check.py (or its folder)")
    ap.add_argument("--min-bal-acc", type=float, default=None)
    ap.add_argument("--margin", type=float, default=0.20)
    ap.add_argument("--title", default=None)
    ap.add_argument("--show-uninterpretable", action="store_true")
    main(ap.parse_args())
