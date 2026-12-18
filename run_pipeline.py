"""Full pipeline: corpus -> per-layer classifiers -> stimuli -> cue weights.

Usage:
    python run_pipeline.py --preset korean --corpus-root /path/to/korean_corpus \
        --stimuli-csv stimuli.csv [--wav-dir stimuli_wavs] [--out-dir results]
    python run_pipeline.py --preset timit --corpus-root /path/to/TIMIT \
        --stimuli-csv stimuli.csv [--wav-dir stimuli_wavs] [--out-dir results_timit]
"""
import argparse
import os
from pathlib import Path


def main(args):
    # config reads the preset at import time, so set it before importing anything
    os.environ["PIPELINE_PRESET"] = args.preset
    import joblib
    import pandas as pd

    from classify import predict_proba_by_layer, train_layer_classifiers
    from config import CORPUS_FORMAT, CLASSES, MODEL_NAME, TRAIN_SPLIT
    from cue_weights import prob_col, weights_by_layer, wide_table
    from dataset import build_dataset, labels
    from encoder import HubertEncoder
    from stimuli import add_standardized_cues, encode_stimuli, load_stimulus_table

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True, parents=True)
    encoder = HubertEncoder(args.model or MODEL_NAME)
    print("===== model loaded ===== ")
    print(encoder)
    print(f"preset={args.preset}  model={encoder.model_name}  classes={CLASSES}")

    # Steps 1-3: encode corpus, extract stop + 40 ms vowel units, pool over time    
    X_train, meta_train = build_dataset(args.corpus_root, TRAIN_SPLIT, encoder, CORPUS_FORMAT, args.out_dir) # note that seoul corpus doesn't have train split
    y_train = labels(meta_train)
    print(f"{TRAIN_SPLIT} tokens: {len(y_train)}  "
          + ", ".join(f"{c}={(y_train == c).sum()}" for c in CLASSES))

    # Step 4: one classifier per layer (binary or multinomial)
    models = train_layer_classifiers(X_train, y_train, meta_train["speaker"])
    joblib.dump(models, out / "layer_classifiers.joblib")

    # Step 5: encode stimuli, pool, classify
    stim = add_standardized_cues(load_stimulus_table(args.stimuli_csv, args.wav_dir))
    X_stim = encode_stimuli(stim, encoder)
    P = predict_proba_by_layer(models, X_stim)        # (n_stim, n_layers+1, n_classes)

    long_df = pd.concat(
        [stim.assign(layer=layer, **{prob_col(c): P[:, layer, k] for k, c in enumerate(CLASSES)})
         for layer in range(P.shape[1])],
        ignore_index=True,
    )
    long_df.to_csv(out / "stimulus_decisions_by_layer.csv", index=False)

    # Step 6: one binomial GLM per pair per layer (paper's individual-level analysis)
    weights = weights_by_layer(long_df, weight_by_pair_mass=not args.unweighted)
    weights.to_csv(out / "cue_weights_by_layer.csv", index=False)
    wide = wide_table(weights)
    wide.to_csv(out / "cue_weights_by_layer_wide.csv", index=False)
    print(wide.round(2).to_string(index=False))
    if not weights["converged"].all():
        print("\nNot converged:\n", weights.loc[~weights["converged"], ["layer", "pair"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["korean", "timit"],
                    default=os.environ.get("PIPELINE_PRESET", "korean"))
    ap.add_argument("--corpus-root", "--timit-root", dest="corpus_root", required=True)
    ap.add_argument("--stimuli-csv", required=True)
    ap.add_argument("--wav-dir", default=None)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--model", default=None, help="override the preset's HuBERT checkpoint")
    ap.add_argument("--unweighted", action="store_true",
                    help="3-way only: weight stimuli equally instead of by p_A + p_B")
    main(ap.parse_args())
