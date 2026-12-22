"""Plot cue weights (GLM betas) across HuBERT layers.

x = layer, y = beta, one line per cue (VOT, f0, closure), one panel per
contrast pair (3 panels for the Korean preset, 1 for TIMIT). Reads the long
table written by run_pipeline.py, so it works for either preset.

Usage:
    python plot_cue_weights.py results/cue_weights_by_layer.csv [-o cue_weights.png]
        [--absolute]  # plot |beta| (magnitude of reliance, ignoring direction)
        [--relative]  # plot each cue's share of the summed |beta| (scale-free, 0-1)
        [--human results/human_weights_by_subject.csv]  # from human_weights.py: draw the
                                                        # human listeners as a band
        [--human-band sd|se]
        [--layer-accuracy results/sanity]  # sanity_check.py output: layers whose held-out
                                           # accuracy is too low are hatched, not drawn
        [--min-bal-acc 0.6 | --margin 0.2] [--show-uninterpretable]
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


def _status_by_layer(g):
    if "layer_status" not in g:
        return pd.Series("unchecked", index=g["layer"].values)
    return g.set_index("layer")["layer_status"].fillna("unchecked")


def _transform(df, cues, metric):
    """Per-row view of the betas: signed, absolute, or each cue's share of the
    summed |beta| over `cues`. Applied to a layer's row and to a listener's row
    alike, so layers and listeners are compared on the same quantity."""
    t = df[cues].astype(float)
    if metric == "abs":
        return t.abs()
    if metric == "rel":
        a = t.abs()
        return a.div(a.sum(axis=1).where(a.sum(axis=1) > 0), axis=0)
    return t


def _draw_human(ax, hpair, cues, metric, band, xlim):
    """Human listeners as a horizontal band (mean +- SD across listeners, or SE),
    one per cue. Transformation is done per listener, then averaged."""
    from human_weights import usable_listeners
    h = usable_listeners(hpair)
    h = h.dropna(subset=cues)
    if h.empty:
        return 0
    t = _transform(h, cues, metric)
    for cue in cues:
        m, sd = t[cue].mean(), t[cue].std(ddof=1)
        half = sd if band == "sd" else sd / len(t) ** 0.5
        c = CUE_STYLE[cue]["color"]
        ax.axhspan(m - half, m + half, color=c, alpha=0.13, lw=0, zorder=1)
        ax.hlines(m, *xlim, color=c, lw=1.6, ls=(0, (1.5, 2)), zorder=2)
    return len(t)


def plot(weights, absolute=False, show_uninterpretable=False, metric=None,
         human=None, human_band="sd", title=None):
    """Layers whose held-out accuracy is below the threshold are marked as not
    interpretable: hatched band, no line (dashed grey ghost line with
    show_uninterpretable). Layer accuracy is printed under each tick."""
    # a cue that did not vary across stimuli has NaN weights: do not draw it
    cues = [c for c in CUE_STYLE if c in weights.columns and weights[c].notna().any()]
    metric = metric or ("abs" if absolute else "beta")
    n_human = 0
    pairs = list(dict.fromkeys(weights["pair"]))          # keep file order
    fig, axes = plt.subplots(1, len(pairs), figsize=(max(4.2 * len(pairs) + 0.6, 8.0), 3.9),
                             sharey=True, squeeze=False)
    axes = axes[0]
    label_ends = []
    any_flagged = any_unchecked = False

    for ax, pair in zip(axes, pairs):
        g = weights[weights["pair"] == pair].sort_values("layer")
        status = _status_by_layer(g)
        bad = (g["layer"].map(status) == "not_interpretable").to_numpy()
        any_flagged |= bad.any()
        any_unchecked |= (status == "unchecked").any()

        for layer in g["layer"][bad]:
            ax.axvspan(layer - 0.5, layer + 0.5, facecolor="#f5f5f5", edgecolor="#cccccc",
                       hatch="////", linewidth=0, zorder=0)
        ax.axhline(0, color=TEXT_2, lw=0.8, ls="--", zorder=1)

        T = _transform(g, cues, metric)
        if human is not None:
            hp = human[human["pair"] == pair]
            xlim = (g["layer"].min() - 0.5, g["layer"].max() + 0.5)
            n_human = max(n_human, _draw_human(ax, hp, cues, metric, human_band, xlim))
        ends, x_end = {}, None
        good_layers = g["layer"][~bad]
        if len(good_layers):
            x_end = good_layers.iloc[-1]
        for cue in cues:
            st = CUE_STYLE[cue]
            y = T[cue]
            if show_uninterpretable and bad.any():
                ax.plot(g["layer"], y, color="#b5b5b5", lw=1.2, ls="--", zorder=2)
            ax.plot(g["layer"], y.where(~bad), color=st["color"], marker=st["marker"],
                    lw=2, ms=6, mec="white", mew=1, zorder=3, label=st["label"])
            if x_end is not None:
                ends[cue] = y[g["layer"] == x_end].iloc[0]
        if x_end is not None:
            label_ends.append((ax, x_end, ends))
        else:
            ax.text(0.5, 0.5, "no layer reaches the\naccuracy threshold", transform=ax.transAxes,
                    ha="center", va="center", fontsize=9, color=TEXT_2)

        if "converged" in g and not g["converged"].all():
            nc = g.loc[~g["converged"] & ~bad, "layer"].tolist()
            if nc:
                ax.text(0.01, 0.02, f"not converged: layers {nc}", transform=ax.transAxes,
                        fontsize=7.5, color=TEXT_2)

        ax.set_title(PAIR_TITLES.get(pair, pair), fontsize=10, color=TEXT, loc="left")
        layers = sorted(g["layer"].unique())
        ax.set_xticks(layers)
        if "layer_bal_acc" in g:
            acc = g.set_index("layer")["layer_bal_acc"]
            ax.set_xticklabels([f"{l}\n{acc[l]:.2f}" if pd.notna(acc[l]) else str(l) for l in layers])
            ax.set_xlabel("HuBERT layer / held-out balanced accuracy", color=TEXT_2, fontsize=9)
        else:
            ax.set_xlabel("HuBERT layer", color=TEXT_2)
        ax.set_xlim(g["layer"].min() - 0.5, g["layer"].max() + 1.8)   # room for labels
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT_2, labelsize=7.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)

    # direct labels at line ends (identity not by colour alone), nudged apart
    # so near-equal end values don't overlap
    lo, hi = axes[0].get_ylim()
    gap = 0.07 * (hi - lo)
    for ax, x_end, ends in label_ends:
        if not ends:
            continue
        order = sorted(ends, key=ends.get)
        ys = [ends[c] for c in order]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + gap)
        shift = (sum(ends.values()) - sum(ys)) / len(ys)   # keep the group centred
        for cue, y in zip(order, ys):
            ax.annotate(CUE_STYLE[cue]["label"], (x_end, y + shift), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8.5, color=TEXT,
                        bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.9), zorder=5)

    if metric == "rel":
        axes[0].set_ylim(0, 1)
    elif not label_ends and not n_human:     # nothing drawn: a neutral axis, not 1e-17 ticks
        axes[0].set_ylim(0 if metric == "abs" else -1, 1)
    axes[0].set_ylabel({"abs": "|β| (z-scored cues)", "rel": "share of total |β|"}.get(
        metric, "β (z-scored cues)"), color=TEXT_2)
    handles, labels = axes[0].get_legend_handles_labels()
    if n_human:
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], color=TEXT_2, lw=1.6, ls=(0, (1.5, 2))))
        labels.append(f"human listeners (mean ± {'SD' if human_band == 'sd' else 'SE'}, "
                      f"n={n_human}); lines = layers")
    fig.legend(handles, labels, loc="upper right", ncol=len(handles), frameon=False,
               fontsize=9, bbox_to_anchor=(1, 0.93 if title else 1.0))

    note = None
    if any_flagged and "layer_threshold" in weights:
        thr = weights["layer_threshold"].dropna().iloc[0]
        ch = weights["chance_level"].dropna().iloc[0] if "chance_level" in weights else float("nan")
        note = (f"Hatched layers: held-out balanced accuracy below {thr:.2f} (chance {ch:.2f}); "
                "weights are not interpretable and are not drawn"
                + (" (dashed grey = shown for reference)." if show_uninterpretable else "."))
    elif any_unchecked:
        note = "Layer accuracy not checked: pass --layer-accuracy to mark uninterpretable layers."
    if note:
        fig.text(0.01, 0.01, note, fontsize=7.5, color=TEXT_2, ha="left", va="bottom")
    if title:
        import textwrap
        fig.suptitle(textwrap.fill(title, max(30, int(fig.get_figwidth() * 11))), x=0.01, y=0.995,
                     ha="left", va="top", fontsize=10, color=TEXT)
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 0.93 if not title else 0.84))
    return fig


def main(args):
    weights = pd.read_csv(args.csv)
    missing = {"layer", "pair"} - set(weights.columns)
    if missing:
        raise ValueError(f"{args.csv} lacks {missing}; pass cue_weights_by_layer.csv "
                         "(the long table), not the _wide one")

    if args.layer_accuracy:
        from layer_quality import attach_quality, describe, layer_quality
        quality = layer_quality(args.layer_accuracy, args.min_bal_acc, args.margin)
        weights = attach_quality(weights, quality)
        print(describe(quality))
        flagged = Path(args.csv).with_name(Path(args.csv).stem + "_flagged.csv")
        weights.to_csv(flagged, index=False)
        print(f"saved {flagged}")

    metric = "rel" if args.relative else ("abs" if args.absolute else "beta")
    human = pd.read_csv(args.human, dtype={"sub": str}) if args.human else None
    if human is not None and not set(human["pair"]) & set(weights["pair"]):
        raise ValueError(f"{args.human} has pairs {sorted(set(human['pair']))}, none of which are in "
                         f"{args.csv} ({sorted(set(weights['pair']))}): wrong preset?")
    out = Path(args.out) if args.out else Path(args.csv).with_name(
        "cue_weights_by_layer" + {"abs": "_abs", "rel": "_rel", "beta": ""}[metric]
        + ("_human" if human is not None else "") + ".png")
    fig = plot(weights, show_uninterpretable=args.show_uninterpretable, metric=metric,
               human=human, human_band=args.human_band, title=args.title)
    fig.savefig(out, dpi=200, facecolor="white")
    if out.suffix != ".pdf":
        fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"saved {out} (+ .pdf)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="cue_weights_by_layer.csv from run_pipeline.py")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--absolute", action="store_true", help="plot |beta|")
    ap.add_argument("--title", default=None, help="figure title")
    ap.add_argument("--relative", action="store_true",
                    help="plot each cue's share of the summed |beta| (scale-free)")
    ap.add_argument("--human", default=None,
                    help="human_weights_by_subject.csv from human_weights.py: draw listeners as a band")
    ap.add_argument("--human-band", choices=["sd", "se"], default="sd",
                    help="band = mean +- SD across listeners (default; a layer is one listener) or SE of the mean")
    ap.add_argument("--layer-accuracy", default=None,
                    help="heldout_by_layer.csv from sanity_check.py (or a folder containing it): "
                         "layers below the accuracy threshold are marked not interpretable")
    ap.add_argument("--min-bal-acc", type=float, default=None,
                    help="balanced-accuracy threshold (default: chance + --margin)")
    ap.add_argument("--margin", type=float, default=0.20,
                    help="threshold above chance when --min-bal-acc is not given (default 0.20)")
    ap.add_argument("--show-uninterpretable", action="store_true",
                    help="also draw the weights of flagged layers, as dashed grey lines")
    main(ap.parse_args())