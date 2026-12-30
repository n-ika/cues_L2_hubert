"""Encode English /b/ and /p/ corpus tokens with the KOREAN HuBERT, for the L2 dose experiment.

This is a separate step because config.py reads the preset when it is imported: the English
token definition (stops, vowels, corpus format) needs the English corpus' preset, while the
dose experiment itself runs with preset 'korean'. This script runs with the English corpus'
preset but the Korean checkpoint, and writes one file that run_l2_dose.py loads:

    python encode_english_tokens.py --corpus buckeye --root /path/to/buckeye \
        --out results_korean_l2_dose/english_tokens_koreanhubert.joblib

--corpus buckeye (default): TRAIN = 32 Buckeye speakers, TEST = the 8 held-out speakers of
                            config's buckeye preset (TEST_SPEAKERS).
--corpus timit:             TIMIT's own TRAIN / TEST (kept for reference).

File contents (joblib dict): {"TRAIN": (X, meta), "TEST": (X, meta), "model": name, "corpus": name}
    X    (n_tokens, n_layers+1, dim) time-averaged over the stop + 40 ms of vowel
    meta one row per token (speaker, label b/p, ...)
Per-split encodings are also cached in cache/ like every other dataset.
"""
import argparse
import os
from pathlib import Path


def main(args):
    os.environ["PIPELINE_PRESET"] = args.corpus      # before importing config
    if args.word_initial:
        os.environ["PIPELINE_WORD_INITIAL"] = args.word_initial
    import joblib

    from config import CORPUS_FORMAT, PRESETS, WORD_INITIAL_ONLY
    from dataset import build_dataset, labels
    from encoder import HubertEncoder

    model = args.model or PRESETS["korean"]["MODEL_NAME"]
    encoder = HubertEncoder(model, device=args.device)
    print(f"{args.corpus} tokens with {encoder.model_name}  (word_initial_only={WORD_INITIAL_ONLY})")

    out = {"model": encoder.model_name, "corpus": args.corpus}
    for split in ("TRAIN", "TEST"):
        X, meta = build_dataset(args.root, split, encoder, CORPUS_FORMAT, args.out_dir or ".")
        y = labels(meta)
        print(f"  {split}: {len(y)} tokens, " + ", ".join(
            f"{c}={(y == c).sum()}" for c in sorted(set(y))) + f", {meta['speaker'].nunique()} speakers")
        out[split] = (X, meta)
    if set(out["TRAIN"][1]["speaker"]) & set(out["TEST"][1]["speaker"]):
        raise SystemExit("a speaker is in both TRAIN and TEST")
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(out, path)
    print(f"saved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["buckeye", "timit"], default="buckeye")
    ap.add_argument("--root", "--timit-root", dest="root", required=True,
                    help="Buckeye folder (speaker folders s01..s40 below it), or TIMIT with TRAIN/ TEST/")
    ap.add_argument("--out", required=True, help="output .joblib")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--model", default=None, help="default: the Korean preset's checkpoint")
    ap.add_argument("--device", default=None)
    ap.add_argument("--word-initial", choices=["true", "false"], default=None)
    main(ap.parse_args())
