"""Separate sanity checks (run before trusting the stimulus results).

1) Held-out accuracy per layer: train on the TRAIN split, test on TEST
   (different speakers).
2) Context-leakage probe: can the segment AFTER the vowel be decoded from the
   pooled vectors (speaker-grouped CV)? The window includes 40 ms of the vowel,
   so the vowel itself is decodable by construction; the post-vowel segment
   lies wholly outside the window. Accuracy rising above the majority baseline
   in deeper layers relative to layer 0 indicates transformer leakage.

Usage:
    python sanity_check.py --preset timit --corpus-root /path/to/TIMIT \
        [--models results_timit/layer_classifiers.joblib]
"""
import argparse
import os
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns

from config import CORPUS_FORMAT, CLASSES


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



def main(args):
    os.environ["PIPELINE_PRESET"] = args.preset

    from classify import (
        evaluate_layers,
        evaluate_layers_cv,
        load_or_train,
    )

    from config import (
        CACHE_DIR,
        MODEL_NAME,
        TEST_SPLIT,
        TRAIN_SPLIT,
    )

    from dataset import build_dataset, labels
    from encoder import HubertEncoder

    encoder = HubertEncoder(args.model or MODEL_NAME)

    CACHE_DIR.mkdir(exist_ok=True, parents=True)

    if args.preset == "timit":

        # --------------------------------
        # TIMIT: predefined train/test
        # --------------------------------

        X_tr, meta_tr = build_dataset(
            args.corpus_root,
            TRAIN_SPLIT,
            encoder,
            CORPUS_FORMAT,
            args.out
        )

        X_te, meta_te = build_dataset(
            args.corpus_root,
            TEST_SPLIT,
            encoder,
            CORPUS_FORMAT,
            args.out
        )

        models = load_or_train(
            args.models,
            X_tr,
            labels(meta_tr),
            meta_tr["speaker"]
        )

        print("\n[1] Held-out classification")
        print(
            evaluate_layers(
                models,
                X_te,
                labels(meta_te)
            ).round(3).to_string(index=False)
        )

        print("\n[2] Context probe")
        print(
            context_probe(X_tr, meta_tr)
            .round(3).to_string(index=False)
        )

    else:

        # --------------------------------
        # SEOUL: load complete corpus
        # --------------------------------

        X, meta = build_dataset(
            args.corpus_root,
            None,
            encoder,
            CORPUS_FORMAT,
            args.out
        )

        print(f"Dataset shape: {X.shape}")
        print(f"Speakers: {meta['speaker'].nunique()}")

        print("\n[1] Speaker-grouped phoneme classification")

        results, details = evaluate_layers_cv(
            X,
            labels(meta),
            meta["speaker"],
            n_splits=5
        )

        print(results.round(3))

        print("\n[2] Context probe")

        print(
            context_probe(X, meta)
            .round(3).to_string(index=False)
        )

        plt.figure(figsize=(12, 10), dpi=250)

        print(details[6]["confusion_matrix"])

        # confusion heatmap
        plt.figure(figsize=(10, 8), dpi=250)

        sns.heatmap(
            details[10]["confusion_matrix"],
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            vmin=0,
            vmax=1,
            annot_kws={"size": 16},  # Larger numbers
            linewidths=2,            # Space between squares
            linecolor="white"        # White separation
        )

        plt.xlabel("Predicted phoneme", fontsize=18, labelpad=12)
        plt.ylabel("Actual phoneme", fontsize=18, labelpad=12)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15, rotation=0)
        plt.title(f"Confusion Matrix: {args.model}")
        plt.tight_layout()

        model = os.path.split(args.model)[1]

        if not os.path.exists(os.path.join(args.out, model)):
            print(f'making figure output path: {os.path.join(args.out, model)}')
            os.makedirs(os.path.join(args.out, model))

        plt.savefig(f'{args.out}/{model}_cm.png', dpi=250, bbox_inches='tight')

        # accuracy by layer 
        plt.figure(figsize=(6, 6), dpi=250)

        plt.plot(results["layer"], results["acc"],
                marker="o", label="accuracy")

        plt.axhline(
            results["chance_baseline"].iloc[0],
            color="gray", linestyle="--",
            label="chance"
        )

        plt.axhline(
            results["majority_baseline"].iloc[0],
            color="pink", linestyle="--",
            label="majority baseline"
        )

        plt.xticks(
            ticks=np.arange(len(results)),
            labels=results["layer"].astype(int),
            fontsize=12
)

        plt.xlabel("Layers")
        plt.ylabel("Accuracy")
        plt.title(f"Phoneme Classification Accuracy by Layer for \n {model}")
        plt.legend()
        plt.tight_layout()

        plt.savefig(f'{args.out}/{model}_accuracy.png', dpi=250, bbox_inches='tight')



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["korean", "timit"],
                    default=os.environ.get("PIPELINE_PRESET", "korean"))
    ap.add_argument("--corpus-root", "--timit-root", dest="corpus_root", required=True)
    ap.add_argument("--models", default="results/layer_classifiers.joblib",
                    help="must have been trained with the same preset")
    ap.add_argument("--model", default=None, help="override the preset's HuBERT checkpoint")
    ap.add_argument("--out", default='./sanity_out', help="")
    main(ap.parse_args())
