"""Decision maps: for every layer, a VOT x f0 heatmap of what the layer decides.

One panel per HuBERT layer. x = VOT, y = f0 (one cell per stimulus value, as in the
experiment's grid). Hue = the category the layer picks (the one with the highest
probability); colour strength = how sure it is (white = chance-level uncertainty,
full colour = certain). Closure is not an axis: each cell is the mean of the
layer's probabilities over the closure durations (3 for these stimuli).

Works for any stimulus_decisions_by_layer.csv from run_pipeline.py, and is meant
for the L2 run (Korean model on the English stimuli):

    python plot_heatmaps.py results_korean_l2/stimulus_decisions_by_layer.csv \
        --layer-accuracy results_korean/sanity

--layer-accuracy: sanity_check.py output (file or folder). It belongs to the
CLASSIFIER, which L1 and L2 share, so L2 uses the Korean-corpus accuracy.
Layers below the threshold are hatched and not drawn (--show-uninterpretable
draws them faded).
Writes <csv folder>/decision_maps_all_closures.png/.pdf (the average over all closure
durations) and, with --by-closure, decision_maps_closure<N>.png: one figure per closure
value, to check that the average is not hiding anything.

--classes b,p   draw only these categories (L2: the English voiced/voiceless contrast,
                from the p_b / p_p columns). Probabilities are renormalised over them;
                the mass on the categories left out (Korean fortis) is stated in the footnote.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

# Okabe-Ito (colour-blind safe as a set), one per category.
CATEGORY_COLORS = {
    "lenis": "#0072B2", "fortis": "#E69F00", "aspirated": "#CC79A7",   # Korean
    "b": "#0072B2", "p": "#E69F00",                                    # English (TIMIT preset)
}
FALLBACK = ["#0072B2", "#E69F00", "#CC79A7", "#009E73"]
TEXT, TEXT_2, GRID = "#1a1a1a", "#6b6b6b", "#e7e7e7"


DISPLAY = {"b": "/b/ voiced", "p": "/p/ voiceless"}


def class_columns(df, classes=None):
    allp = [c for c in df.columns if c.startswith("p_")]
    if classes:
        cols = [f"p_{c}" for c in classes]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"no column(s) {missing} in the file; it has {allp}")
    else:
        cols = allp
        if {"p_b", "p_p"} <= set(cols) and len(cols) > 2:
            raise ValueError(f"the file has two class sets {cols}: say which to draw, "
                             "e.g. --classes b,p (English contrast) or --classes aspirated,fortis,lenis")
    if len(cols) < 2:
        raise ValueError("expected p_<class> columns (a stimulus_decisions_by_layer.csv)")
    return cols


def colour_for(cls, i):
    return CATEGORY_COLORS.get(cls, FALLBACK[i % len(FALLBACK)])


def grid_for_layer(g, pcols, closure=None):
    """-> (vots, f0s, P[n_f0, n_vot, n_class]) with probabilities averaged over closure
    (or restricted to one closure value)."""
    if closure is not None:
        g = g[g["closure"] == closure]
    m = g.groupby(["f0", "vot"])[pcols].mean()
    vots = sorted(g["vot"].unique())
    f0s = sorted(g["f0"].unique())
    P = np.full((len(f0s), len(vots), len(pcols)), np.nan)
    for (f0, vot), row in m.iterrows():
        P[f0s.index(f0), vots.index(vot)] = row.to_numpy()
    return vots, f0s, P


def to_rgb(P, colours):
    """Hue = most probable class; strength = confidence rescaled so that a uniform
    posterior is white and a certain one is the full colour."""
    k = P.shape[-1]
    win = np.nanargmax(np.nan_to_num(P, nan=-1), axis=-1)
    conf = np.nanmax(P, axis=-1)
    strength = np.clip((conf - 1 / k) / (1 - 1 / k), 0, 1)
    base = np.array([mcolors.to_rgb(c) for c in colours])[win]
    rgb = 1 - strength[..., None] * (1 - base)
    rgb[np.isnan(conf)] = 1
    return rgb


def _status(quality):
    if quality is None:
        return None
    return quality.set_index("layer")


def draw(long_df, quality=None, show_uninterpretable=False, closure=None, title=None,
         classes=None):
    pcols = class_columns(long_df, classes)
    classes = [c[2:] for c in pcols]
    # mass the layer puts on categories that are not drawn (L2: fortis), then renormalise
    other = [c for c in long_df.columns if c.startswith("p_") and c not in pcols
             and not ({"p_b", "p_p"} <= set(pcols) and c in ("p_b", "p_p"))]
    left_out = None
    if classes in (["b", "p"],) and other:
        left_out = float(1 - long_df[pcols].sum(axis=1).mean())
    long_df = long_df.copy()
    tot = long_df[pcols].sum(axis=1).replace(0, np.nan)
    long_df[pcols] = long_df[pcols].div(tot, axis=0)
    colours = [colour_for(c, i) for i, c in enumerate(classes)]
    layers = sorted(long_df["layer"].unique())
    ncol = 5 if len(layers) > 9 else 3
    nrow = int(np.ceil((len(layers) + 1) / ncol))        # +1: legend slot
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.55 * ncol + 0.4, 2.6 * nrow + 0.9),
                             squeeze=False)
    qs = _status(quality)
    n_bad = 0

    for i, layer in enumerate(layers):
        ax = axes[i // ncol][i % ncol]
        g = long_df[long_df["layer"] == layer]
        vots, f0s, P = grid_for_layer(g, pcols, closure)
        bad = qs is not None and qs.loc[layer, "layer_status"] == "not_interpretable"
        n_bad += bad
        if not bad or show_uninterpretable:
            rgb = to_rgb(P, colours)
            ax.imshow(rgb if not bad else 1 - 0.35 * (1 - rgb), origin="lower", aspect="auto",
                      interpolation="nearest", extent=(-0.5, len(vots) - 0.5, -0.5, len(f0s) - 0.5))
        else:
            ax.set_facecolor("#f5f5f5")
            ax.add_patch(plt.Rectangle((-0.5, -0.5), len(vots), len(f0s), facecolor="#f5f5f5",
                                       edgecolor="#cccccc", hatch="////", lw=0))
            ax.set_xlim(-0.5, len(vots) - 0.5)
            ax.set_ylim(-0.5, len(f0s) - 0.5)
            ax.text(0.5, 0.5, "not interpretable", transform=ax.transAxes, ha="center",
                    va="center", fontsize=8, color=TEXT_2,
                    bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9))
        acc = f" · {qs.loc[layer, 'bal_acc']:.2f}" if qs is not None else ""
        ax.set_title(f"layer {layer}{acc}", fontsize=9, color=TEXT, loc="left")
        # tick labels every other cell so 7 values stay readable
        step = 2 if len(vots) > 5 else 1
        ax.set_xticks(range(0, len(vots), step), [str(v) for v in vots[::step]])
        ax.set_yticks(range(0, len(f0s), step), [str(v) for v in f0s[::step]])
        ax.tick_params(labelsize=7, colors=TEXT_2, length=2)
        for side in ax.spines.values():
            side.set_color(GRID)
        if i // ncol == nrow - 1 or (i + ncol) >= len(layers) + 1:
            ax.set_xlabel("VOT (ms)", fontsize=8, color=TEXT_2)
        if i % ncol == 0:
            ax.set_ylabel("f0 (Hz)", fontsize=8, color=TEXT_2)

    # legend in the first free slot, remaining free slots off
    free = [axes[j // ncol][j % ncol] for j in range(len(layers), nrow * ncol)]
    for ax in free:
        ax.axis("off")
    lax = free[0]
    handles = [Patch(fc=c, ec="none", label=DISPLAY.get(cls, cls)) for cls, c in zip(classes, colours)]
    lax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9, title="layer decides",
               title_fontsize=9, alignment="left")
    grad = np.linspace(0, 1, 64)[None, :]
    inset = lax.inset_axes([0.0, 0.18, 0.9, 0.12])
    inset.imshow(1 - grad[..., None] * (1 - np.array(mcolors.to_rgb("#555555"))),
                 aspect="auto", extent=(1 / len(classes), 1, 0, 1))
    inset.set_yticks([])
    inset.set_xticks([1 / len(classes), 1])
    inset.set_xticklabels(["unsure", "certain"], fontsize=7, color=TEXT_2)
    inset.tick_params(length=2)
    for side in inset.spines.values():
        side.set_visible(False)
    lax.text(0.0, 0.34, "colour strength = probability of the\nwinning category", fontsize=7,
             color=TEXT_2, transform=lax.transAxes, va="bottom")

    sub = "mean over closure durations" if closure is None else f"closure = {closure} ms"
    fig.suptitle((title or "Decision map per layer") + f"   ({sub})", x=0.01, ha="left",
                 fontsize=11, color=TEXT)
    if quality is not None and n_bad:
        thr = quality["threshold"].iloc[0]
        ch = quality["chance_level"].iloc[0]
        fig.text(0.01, 0.005, f"Hatched layers: classifier's held-out balanced accuracy on the corpus below "
                 f"{thr:.2f} (chance {ch:.2f}); not drawn. Number after the layer = that accuracy.",
                 fontsize=7.5, color=TEXT_2, ha="left", va="bottom")
    elif quality is None:
        fig.text(0.01, 0.005, "Layer accuracy not checked: pass --layer-accuracy to mark "
                 "uninterpretable layers.", fontsize=7.5, color=TEXT_2, ha="left", va="bottom")
    if left_out is not None:
        fig.text(0.01, 0.025, f"Probabilities are renormalised over {' and '.join(classes)}; on average "
                 f"{left_out:.0%} of the model's probability went to the Korean categories not mapped to /b/ or /p/ (fortis by default).",
                 fontsize=7.5, color=TEXT_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05 if left_out is not None else 0.03, 1, 0.95))
    return fig


def main(args):
    long_df = pd.read_csv(args.csv)
    missing = {"layer", "vot", "f0", "closure"} - set(long_df.columns)
    if missing:
        raise ValueError(f"{args.csv} lacks {missing}; pass stimulus_decisions_by_layer.csv")
    quality = None
    if args.layer_accuracy:
        from layer_quality import describe, layer_quality
        quality = layer_quality(args.layer_accuracy, args.min_bal_acc, args.margin)
        print(describe(quality))
    out = Path(args.out) if args.out else Path(args.csv).with_name("decision_maps_all_closures.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    classes = args.classes.split(",") if args.classes else None
    fig = draw(long_df, quality, args.show_uninterpretable, title=args.title, classes=classes)
    fig.savefig(out, dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"saved {out} (+ .pdf)")
    if args.by_closure:
        for c in sorted(long_df["closure"].unique()):
            fig = draw(long_df, quality, args.show_uninterpretable, closure=c, title=args.title,
                       classes=classes)
            p = out.with_name(f"{out.stem.replace('_all_closures', '')}_closure{c}.png")
            fig.savefig(p, dpi=200, facecolor="white")
            plt.close(fig)
            print(f"saved {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="stimulus_decisions_by_layer.csv from run_pipeline.py")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--classes", default=None,
                    help="categories to draw, e.g. b,p (default: all p_ columns)")
    ap.add_argument("--layer-accuracy", default=None,
                    help="sanity_check.py output (file or folder with heldout_by_layer.csv)")
    ap.add_argument("--min-bal-acc", type=float, default=None)
    ap.add_argument("--margin", type=float, default=0.20)
    ap.add_argument("--show-uninterpretable", action="store_true")
    ap.add_argument("--by-closure", action="store_true",
                    help="also one figure per closure value instead of the average")
    main(ap.parse_args())
