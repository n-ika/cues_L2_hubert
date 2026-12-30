"""Plots for the L2 experience sweep (run_l2_dose.py).

    python plot_dose.py results_korean_l2_dose --human results_human/human_weights_by_subject.csv

Reads cue_weights_by_dose.csv, dose_accuracy.csv and dose_decisions_mean.csv from the
folder and writes, for each training family (english_only, korean_plus_english):

  dose_cue_weights_<family>[_abs|_rel].png   one panel per dose, x = layer, lines = cues
  dose_response_<family>[_abs|_rel].png      one panel per layer, x = English tokens learned
  dose_decision_maps_<family>.png            layers (rows) x doses (columns), VOT x f0 maps
  dose_accuracy_<family>.png                 English held-out balanced accuracy, layer x dose
  dose_auc_<family>.png                      English held-out AUC (/b/ vs /p/), layer x dose

The first dose is always "0 tokens": the Korean-corpus classifier with the Korean categories
mapped to /b/ and /p/. Doses are numbers of English (TIMIT) tokens the regression was trained on.
Lines are means over the random token draws, bands +-1 SD over draws. A layer at a given dose is
only drawn if its English held-out balanced accuracy (TIMIT TEST speakers) is at least
chance + margin (0.70); otherwise it is hatched: that classifier does not separate /b/ from /p/,
so its cue weights are noise. Human listeners (pa_* trials) appear as a dotted line and band.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_cue_weights import CUE_STYLE, GRID, TEXT, TEXT_2, _draw_human, _transform
from plot_heatmaps import colour_for, grid_for_layer, to_rgb

FAMILY_TITLE = {
    "english_only": "English-only training (L2 category learned from English alone)",
    "korean_plus_english": "Korean + English training (L1 knowledge kept, English added)",
}
GROUP = ["training", "n_tokens", "dose_label"]


def conditions_for(df, family):
    """Ordered conditions: the 0-token anchor, then this family by increasing token count."""
    anchor = df[df["training"] == "korean_only"]
    fam = df[df["training"] == family]
    keys = pd.concat([anchor, fam])[GROUP].drop_duplicates().sort_values("n_tokens")
    return [tuple(r) for r in keys.itertuples(index=False, name=None)]


def panel_title(cond):
    _, n, label = cond
    if n == 0:
        return "0 English tokens\n(Korean categories only)"
    if label.startswith("all"):
        return f"all English tokens\n({label[5:-1]} tokens)" if "(" in label else "all English tokens"
    return f"{n} English tokens"


def short_label(cond):
    _, n, label = cond
    return f"all\n{label[5:-1]}" if label.startswith("all (") else label


def aggregate(weights, cues, metric):
    """Per-draw transform, then mean and SD over draws -> one row per (condition, layer)."""
    t = _transform(weights, cues, metric)
    d = pd.concat([weights[GROUP + ["layer", "draw"]], t], axis=1)
    mean = d.groupby(GROUP + ["layer"])[cues].mean()
    sd = d.groupby(GROUP + ["layer"])[cues].std().fillna(0)
    return mean, sd


def accuracy_table(acc, col="english_test_bal_acc"):
    return acc.groupby(GROUP + ["layer"])[col].mean()


def ylabel_for(metric):
    return {"abs": "|β| (z-scored cues)", "rel": "share of total |β|"}.get(metric, "β (z-scored cues)")


def _human_pair(human):
    return None if human is None else human[human["pair"] == "voicing"]


def fig_by_dose(weights, acc, conds, cues, metric, thr, human, band, family, n_draws):
    mean, sd = aggregate(weights, cues, metric)
    accm = accuracy_table(acc)
    layers = sorted(weights["layer"].unique())
    fig, axes = plt.subplots(1, len(conds), figsize=(3.3 * len(conds) + 0.7, 4.3), sharey=True,
                             squeeze=False)
    n_h = 0
    for ax, cond in zip(axes[0], conds):
        bad = np.array([accm[cond + (l,)] < thr for l in layers])
        for l, b in zip(layers, bad):
            if b:
                ax.axvspan(l - 0.5, l + 0.5, facecolor="#f5f5f5", edgecolor="#cccccc",
                           hatch="////", linewidth=0, zorder=0)
        xlim = (layers[0] - 0.5, layers[-1] + 0.5)
        if human is not None:
            n_h = max(n_h, _draw_human(ax, human, cues, metric, band, xlim) or 0)
        ax.axhline(0, color=TEXT_2, lw=0.8, ls="--", zorder=1)
        for cue in cues:
            st = CUE_STYLE[cue]
            m = np.array([mean.loc[cond + (l,), cue] for l in layers])
            s = np.array([sd.loc[cond + (l,), cue] for l in layers])
            m, s = np.where(bad, np.nan, m), np.where(bad, np.nan, s)
            ax.fill_between(layers, m - s, m + s, color=st["color"], alpha=0.18, lw=0, zorder=2)
            ax.plot(layers, m, color=st["color"], marker=st["marker"], lw=1.8, ms=4.5, mec="white",
                    mew=0.8, zorder=3, label=st["label"])
        if bad.all():
            ax.text(0.5, 0.5, "no layer separates\n/b/ from /p/", transform=ax.transAxes, ha="center",
                    va="center", fontsize=8.5, color=TEXT_2,
                    bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9))
        ax.set_title(panel_title(cond), fontsize=9.5, color=TEXT, loc="left")
        ax.set_xticks(layers)
        ax.set_xlim(*xlim)
        ax.set_xlabel("HuBERT layer", color=TEXT_2, fontsize=9)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT_2, labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    if metric == "rel":
        axes[0][0].set_ylim(0, 1)
    axes[0][0].set_ylabel(ylabel_for(metric), color=TEXT_2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if n_h:
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], color=TEXT_2, lw=1.6, ls=(0, (1.5, 2))))
        labels.append(f"human listeners (mean ± {'SD' if band == 'sd' else 'SE'}, n={n_h})")
    fig.legend(handles, labels, loc="upper right", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(1, 0.995))
    fig.suptitle(FAMILY_TITLE[family], x=0.01, y=0.995, ha="left", va="top", fontsize=10.5, color=TEXT)
    fig.text(0.01, 0.005, f"Lines: mean over random token draws ({n_draws} per dose; 'all' and 0 have one); "
             f"band ±1 SD over draws. Hatched: English held-out balanced accuracy below {thr:.2f}, not drawn.",
             fontsize=7.5, color=TEXT_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    return fig


def fig_dose_response(weights, acc, conds, cues, metric, thr, human, band, family, n_draws):
    mean, sd = aggregate(weights, cues, metric)
    accm = accuracy_table(acc)
    layers = sorted(weights["layer"].unique())
    ncol = 5
    nrow = int(np.ceil((len(layers) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.9 * ncol + 0.5, 2.55 * nrow + 1.0), sharey=True,
                             squeeze=False)
    x = np.arange(len(conds))
    n_h = 0
    for i, l in enumerate(layers):
        ax = axes[i // ncol][i % ncol]
        bad = np.array([accm[c + (l,)] < thr for c in conds])
        for xi, b in zip(x, bad):
            if b:
                ax.axvspan(xi - 0.5, xi + 0.5, facecolor="#f5f5f5", edgecolor="#cccccc", hatch="////",
                           linewidth=0, zorder=0)
        if human is not None:
            n_h = max(n_h, _draw_human(ax, human, cues, metric, band, (-0.5, len(conds) - 0.5)) or 0)
        ax.axhline(0, color=TEXT_2, lw=0.8, ls="--", zorder=1)
        for cue in cues:
            st = CUE_STYLE[cue]
            m = np.array([mean.loc[c + (l,), cue] for c in conds])
            s = np.array([sd.loc[c + (l,), cue] for c in conds])
            m, s = np.where(bad, np.nan, m), np.where(bad, np.nan, s)
            ax.fill_between(x, m - s, m + s, color=st["color"], alpha=0.18, lw=0, zorder=2)
            ax.plot(x, m, color=st["color"], marker=st["marker"], lw=1.6, ms=4.2, mec="white", mew=0.8,
                    zorder=3, label=st["label"])
        ax.set_title(f"layer {l}", fontsize=9, color=TEXT, loc="left")
        ax.set_xticks(x)
        ax.set_xticklabels([short_label(c) for c in conds], fontsize=7)
        ax.set_xlim(-0.5, len(conds) - 0.5)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT_2, labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        if i // ncol == nrow - 1 or i + ncol >= len(layers):
            ax.set_xlabel("English tokens learned", fontsize=8, color=TEXT_2)
        if i % ncol == 0:
            ax.set_ylabel(ylabel_for(metric), fontsize=8, color=TEXT_2)
    if metric == "rel":
        axes[0][0].set_ylim(0, 1)
    for j in range(len(layers), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    lax = axes[(len(layers)) // ncol][(len(layers)) % ncol]
    handles, labels = axes[0][0].get_legend_handles_labels()
    if n_h:
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], color=TEXT_2, lw=1.6, ls=(0, (1.5, 2))))
        labels.append(f"human listeners\n(mean ± {'SD' if band == 'sd' else 'SE'}, n={n_h})")
    lax.legend(handles, labels, loc="upper left", frameon=False, fontsize=9)
    fig.suptitle(FAMILY_TITLE[family], x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.text(0.01, 0.005, f"Lines: mean over random token draws ({n_draws} per dose); band ±1 SD. "
             f"Hatched: English held-out balanced accuracy below {thr:.2f}, not drawn.",
             fontsize=7.5, color=TEXT_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    return fig


def fig_maps(decisions, acc, conds, thr, family):
    accm = accuracy_table(acc)
    layers = sorted(decisions["layer"].unique())
    fig, axes = plt.subplots(len(layers), len(conds), figsize=(2.15 * len(conds) + 0.9, 1.5 * len(layers) + 1.2),
                             squeeze=False)
    colours = [colour_for("b", 0), colour_for("p", 1)]
    for j, cond in enumerate(conds):
        d_c = decisions[(decisions["training"] == cond[0]) & (decisions["n_tokens"] == cond[1])]
        for i, l in enumerate(layers):
            ax = axes[i][j]
            g = d_c[d_c["layer"] == l]
            vots, f0s, P = grid_for_layer(g, ["p_b", "p_p"])
            if accm[cond + (l,)] < thr:
                ax.set_facecolor("#f5f5f5")
                ax.add_patch(plt.Rectangle((-0.5, -0.5), len(vots), len(f0s), facecolor="#f5f5f5",
                                           edgecolor="#cccccc", hatch="////", lw=0))
                ax.set_xlim(-0.5, len(vots) - 0.5)
                ax.set_ylim(-0.5, len(f0s) - 0.5)
            else:
                ax.imshow(to_rgb(P, colours), origin="lower", aspect="auto", interpolation="nearest",
                          extent=(-0.5, len(vots) - 0.5, -0.5, len(f0s) - 0.5))
            if i == 0:
                ax.set_title(panel_title(cond), fontsize=8.5, color=TEXT, loc="left")
            ax.set_xticks(range(0, len(vots), 2), [str(v) for v in vots[::2]])
            ax.set_yticks(range(0, len(f0s), 2), [str(v) for v in f0s[::2]])
            ax.tick_params(labelsize=6, colors=TEXT_2, length=2)
            if j == 0:
                ax.set_ylabel(f"layer {l}\nf0 (Hz)", fontsize=7.5, color=TEXT_2)
            if i == len(layers) - 1:
                ax.set_xlabel("VOT (ms)", fontsize=7.5, color=TEXT_2)
            for s in ax.spines.values():
                s.set_color(GRID)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=colours[0], label="/b/ voiced"), Patch(fc=colours[1], label="/p/ voiceless")],
               loc="upper right", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(1, 0.998),
               title="colour strength = probability of the winning category", title_fontsize=7.5)
    fig.suptitle(FAMILY_TITLE[family] + "  (mean over closures and draws)", x=0.01, y=0.998, ha="left",
                 va="top", fontsize=10, color=TEXT)
    fig.text(0.01, 0.003, f"Hatched: English held-out balanced accuracy below {thr:.2f}, not drawn.",
             fontsize=7.5, color=TEXT_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.012, 1, 0.965))
    return fig


def fig_accuracy(acc, conds, thr, family, col="english_test_bal_acc"):
    auc = col == "english_test_auc"
    accm = accuracy_table(acc, col)
    layers = sorted(acc["layer"].unique())
    A = np.array([[accm[c + (l,)] for c in conds] for l in layers])
    fig, ax = plt.subplots(figsize=(1.25 * len(conds) + 2.3, 0.33 * len(layers) + 1.8))
    im = ax.imshow(A, aspect="auto", cmap="Blues", vmin=0.5, vmax=1.0, origin="upper")
    for i in range(len(layers)):
        for j in range(len(conds)):
            ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if A[i, j] > 0.8 else TEXT,
                    fontweight="bold" if (not auc and A[i, j] >= thr) else None)
    ax.set_xticks(range(len(conds)), [panel_title(c).replace("\n", " ") for c in conds], fontsize=7.5,
                  rotation=20, ha="right")
    ax.set_yticks(range(len(layers)), [f"layer {l}" for l in layers], fontsize=8)
    what = "AUC, /b/ vs /p/" if auc else "balanced accuracy"
    ax.set_title(f"English held-out {what} (TIMIT TEST speakers)\n{FAMILY_TITLE[family]}",
                 fontsize=9, loc="left", color=TEXT)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label=what.split(",")[0])
    fig.text(0.01, 0.005, "0.5 = chance, 1 = perfect. The gate uses balanced accuracy, not AUC." if auc else
             f"Bold = at or above the {thr:.2f} threshold used to draw a layer.", fontsize=7.5,
             color=TEXT_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def main(args):
    d = Path(args.dir)
    weights = pd.read_csv(d / "cue_weights_by_dose.csv")
    acc = pd.read_csv(d / "dose_accuracy.csv")
    decisions = pd.read_csv(d / "dose_decisions_mean.csv")
    human = None
    if args.human:
        h = pd.read_csv(args.human, dtype={"sub": str})
        human = _human_pair(h)
        if human is None or human.empty:
            raise ValueError(f"{args.human} has no 'voicing' (pa_*) listeners")
    chance = 0.5
    thr = args.min_bal_acc if args.min_bal_acc is not None else chance + args.margin
    cues = [c for c in CUE_STYLE if weights[c].notna().any()]
    metric = "rel" if args.relative else ("abs" if args.absolute else "beta")
    suffix = {"abs": "_abs", "rel": "_rel", "beta": ""}[metric]
    families = [f for f in ("english_only", "korean_plus_english") if (weights["training"] == f).any()]
    if args.family:
        families = [args.family]
    for fam in families:
        conds = conditions_for(weights, fam)
        keep = weights.set_index(GROUP).index.isin(conds)
        w = weights[keep]
        a = acc[acc.set_index(GROUP).index.isin(conds)]
        n_draws = int(w.groupby(GROUP)["draw"].nunique().max())
        print(f"[{fam}] conditions: {[c[1] for c in conds]}  threshold {thr:.2f}")
        outs = {
            f"dose_cue_weights_{fam}{suffix}.png": fig_by_dose(w, a, conds, cues, metric, thr, human,
                                                                args.human_band, fam, n_draws),
            f"dose_response_{fam}{suffix}.png": fig_dose_response(w, a, conds, cues, metric, thr, human,
                                                                   args.human_band, fam, n_draws),
        }
        if metric == "beta":                     # maps and accuracy do not depend on the beta view
            dec = decisions[decisions.set_index(GROUP).index.isin(conds)]
            outs[f"dose_decision_maps_{fam}.png"] = fig_maps(dec, a, conds, thr, fam)
            outs[f"dose_accuracy_{fam}.png"] = fig_accuracy(a, conds, thr, fam)
            if "english_test_auc" in a and a["english_test_auc"].notna().any():
                outs[f"dose_auc_{fam}.png"] = fig_accuracy(a, conds, thr, fam, "english_test_auc")
        for name, fig in outs.items():
            fig.savefig(d / name, dpi=170, facecolor="white")
            if name.startswith("dose_cue_weights") or name.startswith("dose_response"):
                fig.savefig((d / name).with_suffix(".pdf"), facecolor="white")
            plt.close(fig)
            print(f"saved {d / name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", help="results folder of run_l2_dose.py")
    ap.add_argument("--human", default=None, help="human_weights_by_subject.csv (the pa_* listeners are used)")
    ap.add_argument("--human-band", choices=["sd", "se"], default="sd")
    ap.add_argument("--family", choices=["english_only", "korean_plus_english"], default=None)
    ap.add_argument("--absolute", action="store_true")
    ap.add_argument("--relative", action="store_true")
    ap.add_argument("--min-bal-acc", type=float, default=None,
                    help="English held-out balanced accuracy needed to draw a layer (default 0.5 + margin)")
    ap.add_argument("--margin", type=float, default=0.20)
    main(ap.parse_args())
