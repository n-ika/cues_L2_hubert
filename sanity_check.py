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
    from classify import evaluate_layers, load_or_train
    from config import CACHE_DIR, MODEL_NAME, TEST_SPLIT, TRAIN_SPLIT
    from dataset import build_dataset, labels
    from encoder import HubertEncoder

    encoder = HubertEncoder(args.model or MODEL_NAME)
    X_tr, meta_tr = build_dataset(args.corpus_root, TRAIN_SPLIT, encoder)
    X_te, meta_te = build_dataset(args.corpus_root, TEST_SPLIT, encoder)

    CACHE_DIR.mkdir(exist_ok=True, parents=True)
    models = load_or_train(args.models, X_tr, labels(meta_tr), meta_tr["speaker"])

    print(f"\n[1] Held-out classification ({TEST_SPLIT})")
    print(evaluate_layers(models, X_te, labels(meta_te)).round(3).to_string(index=False))

    print(f"\n[2] Context-leakage probe: post-vowel segment ({TRAIN_SPLIT}, speaker-grouped CV)")
    print(context_probe(X_tr, meta_tr).round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["korean", "timit"],
                    default=os.environ.get("PIPELINE_PRESET", "korean"))
    ap.add_argument("--corpus-root", "--timit-root", dest="corpus_root", required=True)
    ap.add_argument("--models", default="results/layer_classifiers.joblib",
                    help="must have been trained with the same preset")
    ap.add_argument("--model", default=None, help="override the preset's HuBERT checkpoint")
    main(ap.parse_args())
