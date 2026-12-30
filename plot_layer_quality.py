"""How well does each layer separate each pair of categories on held-out speakers?

Reads heldout_by_layer.csv (sanity_check.py) and draws, per layer:
  * held-out AUC of every category pair (auc_<pair> columns: 0.5 = chance, 1 = perfect),
    each pair scored only on tokens of its two categories, so a third category cannot
    inflate or deflate it;
  * held-out balanced accuracy (the number the interpretability gate uses), with its
    threshold, and the vowel-only baseline when the file has one.
These come from the same classifier that produces the stimulus decisions, evaluated on
natural corpus tokens of speakers it never saw: it is the 'probe' in the sense of Martin et
al. (2023); no separate probe is trained.

L2 (--l2): the contrast evaluated is English /b/ vs /p/, so only that pair is drawn. With the
Korean classifier read as lenis = /b/, aspirated = /p/ (the 0-English-token condition) it is the
lenis/aspirated AUC, relabelled; fortis is not part of the contrast. Classes assigned to a side
with --voiced / --voiceless must be a single Korean class each (the file only has pairwise AUCs).
For experience > 0 tokens the same quantity is measured directly on English /b/ /p/ tokens:
dose_accuracy.csv / dose_auc_<family>.png from run_l2_dose.py.

Usage:
    python plot_layer_quality.py results_korean/sanity [-o results_korean/layer_quality.png]
        [--min-bal-acc 0.6 | --margin 0.2] [--title "..."]
        [--l2 [--voiced lenis --voiceless aspirated]]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from layer_quality import find_accuracy_csv, layer_quality
from plot_cue_weights import GRID, PAIR_TITLES, TEXT, TEXT_2

PAIR_COLORS = ["#6a3d9a", "#e08214", "#2a9d8f", "#c0392b"]
PAIR_OF = {frozenset(["fortis", "lenis"]): "for_len", frozenset(["aspirated", "fortis"]): "for_asp",
           frozenset(["aspirated", "lenis"]): "len_asp"}


def pair_columns(acc):
    return [c for c in acc.columns if c.startswith("auc_")]


def l2_columns(acc, voiced, voiceless):
    """The one AUC column that is the English /b/-/p/ contrast under the class mapping."""
    for side in (voiced, voiceless):
        if "," in side:
            raise SystemExit("--l2 needs one Korean class per side (the file has only pairwise AUCs); "
                             f"got '{side}'")
    col = "auc_" + PAIR_OF.get(frozenset([voiced, voiceless]), "?")
    if col not in acc:
        raise SystemExit(f"no {col} column in the file: re-run sanity_check.py with the current code")
    return col


def plot(acc, quality, title=None, l2=None):
    """l2 = (column, label): draw only that AUC column, named as the English contrast."""
    pcols = [l2[0]] if l2 else pair_columns(acc)
    fig, axes = plt.subplots(1, 2 if pcols else 1, figsize=(10.5 if pcols else 5.5, 3.8), squeeze=False)
    axes = axes[0]
    layers = acc["layer"]

    if pcols:
        ax = axes[0]
        ax.axhline(0.5, color=TEXT_2, lw=0.8, ls="--")
        for k, c in enumerate(pcols):
            name = c[len("auc_"):]
            lab = l2[1] if l2 else PAIR_TITLES.get(name, name).split("  (")[0]
            ax.plot(layers, acc[c], marker="o", lw=2, ms=5, mec="white", color=PAIR_COLORS[k % 4], label=lab)
        lo = min(0.4, float(acc[pcols].min().min()) - 0.03)
        ax.set_ylim(lo, 1.02)
        ax.set_ylabel("held-out AUC (pair scored on its two categories)", color=TEXT_2, fontsize=9)
        ax.set_title("/b/ vs /p/, 0 English tokens (Korean corpus tokens)" if l2 else "Pairwise separability",
                     loc="left", fontsize=10, color=TEXT)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax = axes[-1]
    thr, chance = quality["threshold"].iloc[0], quality["chance_level"].iloc[0]
    ax.plot(layers, acc["bal_acc"], marker="s", lw=2, ms=5, mec="white", color="#1f78b4",
            label="balanced accuracy")
    ax.axhline(chance, color=TEXT_2, lw=0.8, ls="--", label=f"chance ({chance:.2f})")
    ax.axhline(thr, color="#c0392b", lw=0.9, ls=":", label=f"gate ({thr:.2f})")
    if "vowel_only_bal_acc" in acc:
        ax.axhline(acc["vowel_only_bal_acc"].iloc[0], color="#999999", lw=1, ls="-.",
                   label="following vowel alone")
    ax.set_ylim(min(0.3, chance - 0.05, float(acc["bal_acc"].min()) - 0.03), 1.02)
    ax.set_ylabel("held-out balanced accuracy", color=TEXT_2, fontsize=9)
    ax.set_title("Layer gate", loc="left", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    for ax in axes:
        ax.set_xticks(list(layers))
        ax.set_xlabel("HuBERT layer", color=TEXT_2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT_2, labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93 if title else 1))
    return fig


def main(args):
    acc = pd.read_csv(find_accuracy_csv(args.path))
    if not pair_columns(acc):
        print("NOTE: this heldout_by_layer.csv has no auc_<pair> columns (written by an older "
              "sanity_check.py): re-run sanity_check.py to get per-pair AUC. Plotting accuracy only.")
    q = layer_quality(args.path, args.min_bal_acc, args.margin)
    out = Path(args.out) if args.out else find_accuracy_csv(args.path).parent.parent / "layer_quality.png"
    l2 = None
    if args.l2:
        col = l2_columns(acc, args.voiced, args.voiceless)
        l2 = (col, f"/b/ – /p/  (Korean {args.voiced} = /b/, {args.voiceless} = /p/)")
    fig = plot(acc, q, args.title, l2)
    fig.savefig(out, dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"saved {out} (+ .pdf)")
    if pair_columns(acc):
        cols = ["layer"] + ([l2[0]] if l2 else pair_columns(acc))
        print(acc[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="heldout_by_layer.csv or the sanity folder containing it")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--min-bal-acc", type=float, default=None)
    ap.add_argument("--margin", type=float, default=0.20)
    ap.add_argument("--title", default=None)
    ap.add_argument("--l2", action="store_true",
                    help="draw only the English /b/-/p/ contrast (Korean classifier mapped onto it)")
    ap.add_argument("--voiced", default="lenis", help="--l2: Korean class read as /b/ (default lenis)")
    ap.add_argument("--voiceless", default="aspirated", help="--l2: Korean class read as /p/ (default aspirated)")
    main(ap.parse_args())
