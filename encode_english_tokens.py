"""Encode TIMIT /b/ and /p/ tokens with the KOREAN HuBERT, for the L2 dose experiment.

This is a separate step because config.py reads the preset when it is imported: the
TIMIT token definition (stops, vowels, corpus format) needs preset 'timit', while the
dose experiment itself runs with preset 'korean'. This script runs as 'timit' but uses
the Korean checkpoint, and writes one file that run_l2_dose.py loads:

    python encode_english_tokens.py --timit-root /path/to/TIMIT \
        --out results_korean_l2_dose/english_tokens_koreanhubert.joblib

File contents (joblib dict): {"TRAIN": (X, meta), "TEST": (X, meta), "model": name}
    X    (n_tokens, n_layers+1, dim) time-averaged over closure + release + 40 ms of vowel
    meta one row per token (speaker, label b/p, ...)
Per-split encodings are also cached in cache/ like every other dataset.
"""
import argparse
import os
from pathlib import Path

os.environ["PIPELINE_PRESET"] = "timit"          # before importing config

import joblib


def main(args):
    from config import CORPUS_FORMAT, PRESETS, WORD_INITIAL_ONLY
    from dataset import build_dataset, labels
    from encoder import HubertEncoder

    if args.word_initial:
        raise SystemExit("set PIPELINE_WORD_INITIAL in the environment instead of --word-initial "
                         "(config is already loaded)")
    model = args.model or PRESETS["korean"]["MODEL_NAME"]
    encoder = HubertEncoder(model, device=args.device)
    print(f"TIMIT tokens with {encoder.model_name}  (word_initial_only={WORD_INITIAL_ONLY})")

    out = {"model": encoder.model_name}
    for split in ("TRAIN", "TEST"):
        X, meta = build_dataset(args.timit_root, split, encoder, CORPUS_FORMAT, args.out_dir or ".")
        y = labels(meta)
        print(f"  {split}: {len(y)} tokens, " + ", ".join(
            f"{c}={(y == c).sum()}" for c in sorted(set(y))) + f", {meta['speaker'].nunique()} speakers")
        out[split] = (X, meta)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(out, path)
    print(f"saved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timit-root", required=True, help="folder with TRAIN/ and TEST/")
    ap.add_argument("--out", required=True, help="output .joblib")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--model", default=None, help="default: the Korean preset's checkpoint")
    ap.add_argument("--device", default=None)
    ap.add_argument("--word-initial", default=None)
    main(ap.parse_args())
