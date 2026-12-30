"""Full pipeline: corpus -> per-layer classifiers -> stimuli -> cue weights.

Usage:
    python run_pipeline.py --preset korean --corpus-root /path/to/seoul-corpus \
        --stimuli-csv stimuli.csv [--wav-dir stimuli_wavs] [--out-dir results]
        # corpus root = folder with phonemes.csv, sound-flac/, label-TextGrid/
        # [--annotation-csv F] [--textgrid-dir D] to point at them explicitly
        # [--word-initial true|false] overrides the preset
    python run_pipeline.py --preset timit --corpus-root /path/to/TIMIT \
        --stimuli-csv stimuli.csv [--wav-dir stimuli_wavs] [--out-dir results_timit]

L2 = the Korean model and the Korean classifiers, tested on the ENGLISH /pa/ stimuli.
Nothing about the model changes, only the stimuli, so reuse the classifiers that the
L1 run already trained (no corpus needed):
    python run_pipeline.py --preset korean --stimuli-csv stim_eng/metadata.csv \
        --wav-dir stim_eng --out-dir results_korean_l2 \
        --reuse-classifiers results_korean/layer_classifiers.joblib --contrast english
    # --contrast english: the model's lenis/fortis/aspirated are mapped onto /b/ vs /p/
    # (voiced = lenis, voiceless = aspirated, fortis left out); change with
    # --voiced lenis,fortis --voiceless aspirated etc.
"""
import argparse
import os
from pathlib import Path


def main(args):
    # config reads the preset at import time, so set it before importing anything
    os.environ["PIPELINE_PRESET"] = args.preset
    if args.word_initial:
        os.environ["PIPELINE_WORD_INITIAL"] = args.word_initial
    import joblib
    import pandas as pd

    from classify import predict_proba_by_layer, train_layer_classifiers
    from config import CORPUS_FORMAT, CLASSES, MODEL_NAME, TRAIN_SPLIT, WORD_INITIAL_ONLY
    from config import L2_PAIRS, L2_VOICING_MAP
    from cue_weights import (collapse_classes, multinomial_weights_by_layer, prob_col,
                             weights_by_layer, wide_table)
    from classify import check_classifiers
    from dataset import build_dataset, labels
    from encoder import HubertEncoder
    from stimuli import add_standardized_cues, encode_stimuli, load_stimulus_table

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True, parents=True)
    encoder = HubertEncoder(args.model or MODEL_NAME, device=args.device)
    print("===== model loaded ===== ")
    print(encoder)
    print(f"preset={args.preset}  model={encoder.model_name}  classes={CLASSES}  "
          f"device={encoder.device}  word_initial_only={WORD_INITIAL_ONLY}")

    if args.reuse_classifiers:
        # Steps 1-4 were done by an earlier run (same preset, same model): only the
        # stimuli differ. Used for L2 (Korean model on English stimuli).
        models = joblib.load(args.reuse_classifiers)
        check_classifiers(models, CLASSES)
        print(f"reusing {len(models)} per-layer classifiers from {args.reuse_classifiers} "
              f"(trained on the corpus; not retrained)")
    else:
        if not args.corpus_root:
            raise SystemExit("--corpus-root is required unless --reuse-classifiers is given")
        # Steps 1-3: encode corpus, extract stop + 40 ms vowel units, pool over time
        # (Seoul has no train split: all speakers are used for training.)
        X_train, meta_train = build_dataset(
            args.corpus_root, TRAIN_SPLIT, encoder, CORPUS_FORMAT, args.out_dir,
            annotation_csv=args.annotation_csv, textgrid_dir=args.textgrid_dir)
        y_train = labels(meta_train)
        print(f"{TRAIN_SPLIT} tokens: {len(y_train)}  "
              + ", ".join(f"{c}={(y_train == c).sum()}" for c in CLASSES))

        # Step 4: one classifier per layer (binary or multinomial)
        models = train_layer_classifiers(X_train, y_train, meta_train["speaker"], n_jobs=args.n_jobs)
        joblib.dump(models, out / "layer_classifiers.joblib")

    # Step 5: encode stimuli, pool, classify
    stim = add_standardized_cues(load_stimulus_table(args.stimuli_csv, args.wav_dir))
    X_stim = encode_stimuli(stim, encoder)
    if len(models) != X_stim.shape[1]:
        raise SystemExit(f"{len(models)} classifiers but the encoder gives {X_stim.shape[1]} layers: "
                         "the classifiers were trained with a different model")
    P = predict_proba_by_layer(models, X_stim)        # (n_stim, n_layers+1, n_classes)

    long_df = pd.concat(
        [stim.assign(layer=layer, **{prob_col(c): P[:, layer, k] for k, c in enumerate(CLASSES)})
         for layer in range(P.shape[1])],
        ignore_index=True,
    )

    # L2: the Korean classifier's categories are mapped onto the English contrast
    # (voiced = lenis, voiceless = aspirated by default); one pair, 'voicing', like the
    # English human glm. The original p_<korean class> columns stay in the file.
    pairs = None
    if args.contrast == "english":
        if not L2_VOICING_MAP:
            raise SystemExit(f"--contrast english is not defined for preset '{args.preset}'")
        mapping = {"b": args.voiced.split(",") if args.voiced else L2_VOICING_MAP["b"],
                   "p": args.voiceless.split(",") if args.voiceless else L2_VOICING_MAP["p"]}
        left_out = [c for c in CLASSES if c not in mapping["b"] + mapping["p"]]
        print(f"L2 contrast: voiced /b/ = {mapping['b']}, voiceless /p/ = {mapping['p']}"
              f"{'; left out: ' + str(left_out) if left_out else ''}")
        long_df = collapse_classes(long_df, mapping)
        pairs = L2_PAIRS
    long_df.to_csv(out / "stimulus_decisions_by_layer.csv", index=False)

    # Step 6: one binomial GLM per pair per layer (paper's individual-level analysis)
    weights = weights_by_layer(long_df, weight_by_pair_mass=not args.unweighted, pairs=pairs)
    if pairs:
        weights["voiced_classes"] = ",".join(mapping["b"])
        weights["voiceless_classes"] = ",".join(mapping["p"])
    weights.to_csv(out / "cue_weights_by_layer.csv", index=False)
    # the same fits in stimulus units: boundary (ms/Hz), slope, and how far each cue moves P
    from boundary import model_boundaries
    model_boundaries(weights, long_df).to_csv(out / "boundary_summary.csv", index=False)
    wide = wide_table(weights, pairs=pairs)
    wide.to_csv(out / "cue_weights_by_layer_wide.csv", index=False)
    print(wide.round(2).to_string(index=False))

    # Paper's GROUP analysis (3.1.3): one multinomial logit, first class alphabetically
    # (Aspirated for Korean, b for English) as the reference. Written alongside, not
    # instead of, the pairwise individual-level table above. Not for L2: with one binary
    # pair it would just repeat the pairwise fit.
    if pairs is None:
        multi = multinomial_weights_by_layer(long_df)
        multi.to_csv(out / "cue_weights_multinomial_by_layer.csv", index=False)
    dropped = sorted(set(",".join(weights["cues_dropped"].fillna("")).split(",")) - {""})
    if dropped:
        print(f"\nCue(s) {dropped} do not vary in these stimuli: not in the GLMs, weights are NaN.")
    if not weights["converged"].all():
        print("\nNot converged:\n", weights.loc[~weights["converged"], ["layer", "pair"]])
    print("\nNext: run sanity_check.py, then plot_cue_weights.py --layer-accuracy <sanity output> "
          "to mark layers whose held-out accuracy is too low to interpret. "
          "plot_heatmaps.py draws the per-layer decision maps (VOT x f0); "
          "plot_boundaries.py draws boundary_summary.csv (boundary, range per cue).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["korean", "timit"],
                    default=os.environ.get("PIPELINE_PRESET", "korean"))
    ap.add_argument("--corpus-root", "--timit-root", dest="corpus_root", default=None,
                    help="required unless --reuse-classifiers is given")
    ap.add_argument("--reuse-classifiers", default=None, metavar="JOBLIB",
                    help="layer_classifiers.joblib from an earlier run with the same preset/model: "
                         "skip corpus encoding and training, only encode the stimuli (L2)")
    ap.add_argument("--stimuli-csv", required=True)
    ap.add_argument("--wav-dir", default=None)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--model", default=None, help="override the preset's HuBERT checkpoint")
    ap.add_argument("--annotation-csv", default=None, help="Seoul: phonemes.csv (default: in corpus root)")
    ap.add_argument("--textgrid-dir", default=None, help="Seoul: label-TextGrid folder (default: in corpus root)")
    ap.add_argument("--word-initial", choices=["true", "false"], default=None,
                    help="override the preset's WORD_INITIAL_ONLY")
    ap.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available)")
    ap.add_argument("--n-jobs", type=int, default=None, help="CPU workers for the classifier CV")
    ap.add_argument("--contrast", choices=["native", "english"], default="native",
                    help="native: the preset's own pairs (default). english: L2, map the Korean "
                         "categories onto the English voiced/voiceless contrast (one 'voicing' pair)")
    ap.add_argument("--voiced", default=None, metavar="CLASSES",
                    help="L2: Korean class(es) counted as /b/, comma separated (default: lenis)")
    ap.add_argument("--voiceless", default=None, metavar="CLASSES",
                    help="L2: Korean class(es) counted as /p/ (default: aspirated; e.g. fortis,aspirated)")
    ap.add_argument("--unweighted", action="store_true",
                    help="3-way only: weight stimuli equally instead of by p_A + p_B")
    main(ap.parse_args())
