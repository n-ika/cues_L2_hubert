"""Separate sanity checks (run before trusting the stimulus results).

1) Held-out accuracy per layer: train on the TRAIN split, test on TEST
   (different speakers).
2) Context-leakage probe: can the segment AFTER the vowel be decoded from the
   pooled vectors (speaker-grouped CV)? The window includes 40 ms of the vowel,
   so the vowel itself is decodable by construction; the post-vowel segment
   lies wholly outside the window. Accuracy rising above the majority baseline
   in deeper layers relative to layer 0 indicates transformer leakage.

Korean / Seoul has no TRAIN/TEST split, so check [1] is a speaker-held-out
cross-validation of the SAME classifier the pipeline trains (nested CV; costs
about 5x the training time). --models is only used for TIMIT.

Usage:
    python sanity_check.py --preset timit --corpus-root /path/to/TIMIT \
        [--models results_timit/layer_classifiers.joblib]
    python sanity_check.py --preset korean --corpus-root /path/to/seoul-corpus \
        [--annotation-csv phonemes.csv] [--textgrid-dir label-TextGrid]
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# NOTE: config is imported inside main(), AFTER --preset is applied to the
# environment (it reads the preset at import time).


def context_probe(X, meta, col="post_vowel_phone", top_k=10, n_splits=5):
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    keep = meta[col].isin(meta[col].value_counts().index[:top_k]).to_numpy()
    y, groups, Xk = meta.loc[keep, col], meta.loc[keep, "speaker"], X[keep]
    if y.nunique() < 2 or groups.nunique() < n_splits:
        print(f"  skipped: need >= 2 distinct '{col}' values and >= {n_splits} speakers")
        return pd.DataFrame()
    baseline = y.value_counts(normalize=True).iloc[0]
    rows = []
    for layer in range(Xk.shape[1]):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
        acc = cross_val_score(clf, Xk[:, layer, :], y, groups=groups,
                              cv=GroupKFold(n_splits=n_splits)).mean()
        rows.append(dict(layer=layer, probe_acc=acc, majority_baseline=baseline))
    return pd.DataFrame(rows)



def _save_cm_and_accuracy(results, details, layer, model_dir, model_label, classes):
    """Confusion matrix of one layer + accuracy-by-layer curve."""
    cm = details[layer]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(7, 6), dpi=200)
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=classes, yticklabels=classes, ax=ax,
                annot_kws={"size": 14}, linewidths=2, linecolor="white")
    ax.set_xlabel("Predicted phoneme", fontsize=14)
    ax.set_ylabel("Actual phoneme", fontsize=14)
    ax.set_title(f"Confusion matrix, layer {layer}\n{model_label}")
    fig.tight_layout()
    fig.savefig(os.path.join(model_dir, f"{model_label}_cm.png"), bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=200)
    ax.plot(results["layer"], results["acc"], marker="o", label="accuracy")
    ax.plot(results["layer"], results["bal_acc"], marker="s", label="balanced accuracy")
    ax.axhline(results["chance_baseline"].iloc[0], color="gray", ls="--", label="chance")
    ax.axhline(results["majority_baseline"].iloc[0], color="pink", ls="--", label="majority baseline")
    if "vowel_only_bal_acc" in results:
        ax.axhline(results["vowel_only_bal_acc"].iloc[0], color="gray", ls=":",
                   label="vowel-only (balanced acc.)")
    ax.set_xticks(np.arange(len(results)))
    ax.set_xlabel("Layers")
    ax.set_ylabel("Accuracy (speaker-held-out)")
    ax.set_title(f"Phoneme classification accuracy by layer\n{model_label}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(model_dir, f"{model_label}_accuracy.png"), bbox_inches="tight")
    plt.close(fig)


def main(args):
    os.environ["PIPELINE_PRESET"] = args.preset
    if args.word_initial:
        os.environ["PIPELINE_WORD_INITIAL"] = args.word_initial

    from classify import (evaluate_layers, evaluate_layers_cv, load_or_train,
                          vowel_only_baseline)
    from config import (CACHE_DIR, CLASSES, CORPUS_FORMAT, MODEL_NAME, TEST_SPLIT,
                        TRAIN_SPLIT, WORD_INITIAL_ONLY)
    from dataset import build_dataset, labels
    from encoder import HubertEncoder

    model_name = args.model or MODEL_NAME           # --model is optional
    model_label = os.path.basename(model_name.rstrip("/"))
    model_dir = os.path.join(args.out, model_label)
    os.makedirs(model_dir, exist_ok=True)

    encoder = HubertEncoder(model_name, device=args.device)
    print(f"preset={args.preset}  model={model_name}  word_initial_only={WORD_INITIAL_ONLY}")

    CACHE_DIR.mkdir(exist_ok=True, parents=True)

    if args.preset == "timit":

        # --------------------------------
        # TIMIT: predefined train/test
        # --------------------------------

        X_tr, meta_tr = build_dataset(args.corpus_root, TRAIN_SPLIT, encoder, CORPUS_FORMAT, args.out)
        X_te, meta_te = build_dataset(args.corpus_root, TEST_SPLIT, encoder, CORPUS_FORMAT, args.out)

        models = load_or_train(args.models, X_tr, labels(meta_tr), meta_tr["speaker"])

        print("\n[1] Held-out classification (TIMIT TEST)")
        res = evaluate_layers(models, X_te, labels(meta_te), fig_dir=os.path.join(model_dir, "cm"))
        res["chance_level"] = 1 / len(CLASSES)
        res["vowel_only_bal_acc"] = vowel_only_baseline(
            meta_tr["vowel"], labels(meta_tr), test_vowels=meta_te["vowel"], test_y=labels(meta_te))
        res.to_csv(os.path.join(model_dir, "heldout_by_layer.csv"), index=False)
        print(res.round(3).to_string(index=False))

        print("\n[2] Context probe")
        print(context_probe(X_tr, meta_tr).round(3).to_string(index=False))

    else:

        # --------------------------------
        # SEOUL: no split -> speaker-held-out CV of the pipeline's own classifier
        # --------------------------------

        X, meta = build_dataset(
            args.corpus_root, None, encoder, CORPUS_FORMAT, args.out,
            annotation_csv=args.annotation_csv, textgrid_dir=args.textgrid_dir,
        )

        print(f"Dataset shape: {X.shape}")
        print(f"Speakers: {meta['speaker'].nunique()}")
        print(meta["label"].value_counts().to_string())
        if args.models != ap_default_models:
            print("(--models is ignored for Seoul: the CV below refits the pipeline's "
                  "classifier on training speakers only.)")

        print("\n[1] Speaker-held-out classification (nested CV, same classifier as the pipeline)")
        results, details = evaluate_layers_cv(
            X, labels(meta), meta["speaker"], n_splits=5, n_jobs=args.n_jobs)
        results["chance_level"] = 1 / len(CLASSES)
        results["vowel_only_bal_acc"] = vowel_only_baseline(
            meta["vowel"], labels(meta), speakers=meta["speaker"])
        results.to_csv(os.path.join(model_dir, "heldout_by_layer.csv"), index=False)
        print(results.round(3).to_string(index=False))

        best = int(results.loc[results["bal_acc"].idxmax(), "layer"])
        print(f"\nBest layer by balanced accuracy: {best}")
        print(details[best]["confusion_matrix"].round(2))
        _save_cm_and_accuracy(results, details, best, model_dir, model_label, CLASSES)

        print("\n[2] Context probe")
        probe = context_probe(X, meta)
        print(probe.round(3).to_string(index=False))


ap_default_models = "results/layer_classifiers.joblib"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["korean", "timit"],
                    default=os.environ.get("PIPELINE_PRESET", "korean"))
    ap.add_argument("--corpus-root", "--timit-root", dest="corpus_root", required=True)
    ap.add_argument("--models", default=ap_default_models,
                    help="TIMIT only: classifiers trained by run_pipeline.py with this preset")
    ap.add_argument("--model", default=None, help="override the preset's HuBERT checkpoint")
    ap.add_argument("--out", default="./sanity_out", help="output folder for figures and tables")
    ap.add_argument("--annotation-csv", default=None, help="Seoul: phonemes.csv (default: in corpus root)")
    ap.add_argument("--textgrid-dir", default=None, help="Seoul: label-TextGrid folder (default: in corpus root)")
    ap.add_argument("--word-initial", choices=["true", "false"], default=None,
                    help="override the preset's WORD_INITIAL_ONLY")
    ap.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available)")
    ap.add_argument("--n-jobs", type=int, default=None, help="CPU workers for the classifier CV")
    main(ap.parse_args())
