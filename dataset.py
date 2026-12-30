
"""Steps 1-3: encode corpus, extract stop+40ms-vowel units,
pool, and cache features for TIMIT or Seoul.
"""

from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import (
    CACHE_DIR,
    CLASSES,
    MODEL_NAME,
    PRESET,
    CORPUS_FORMAT,
    extraction_signature,
)

from corpus import find_tokens
from encoder import load_audio
from pooling import pool_segment

def build_dataset(
    root,
    split,
    encoder,
    corpus,
    out_dir, 
    annotation_csv=None,
    use_cache=True,
    textgrid_dir=None,
):
    """
    Returns:
        X: (n_tokens, n_layers+1, dim)
        meta: metadata DataFrame

    TIMIT:
        root = corpus directory
        split = train/test/dev

    Seoul:
        root = corpus folder (phonemes.csv, sound-flac/, label-TextGrid/),
               or an audio folder plus annotation_csv
        split = ignored (the corpus has no train/test split)
        annotation_csv, textgrid_dir = optional explicit paths

    Cache: the file name carries a hash of everything that changes which
    tokens are extracted (STOPS, VOWELS, window, word-initial switch, model),
    so a stale cache is never reused.
    """

    if corpus != CORPUS_FORMAT:
        raise ValueError(
            f"Requested corpus '{corpus}' does not match "
            f"active config format '{CORPUS_FORMAT}'."
        )

    CACHE_DIR.mkdir(exist_ok=True, parents=True)

    model_name = getattr(encoder, "model_name", MODEL_NAME)
    tag = model_name.replace("/", "__")
    # One Seoul dataset: callers must not need to agree on a split label.
    split_tag = split if corpus in ("timit", "buckeye") else "all"
    sig = extraction_signature(model_name)

    cache = CACHE_DIR / f"{PRESET}_{corpus}_{split_tag}_{tag}_{sig}.joblib"

    if use_cache and cache.exists():
        return joblib.load(cache)

    feats = []
    rows = []

    # --------------------------------------------------------
    # Extract tokens using the appropriate corpus reader
    # --------------------------------------------------------

    tokens = find_tokens(
        root=root,
        split=split if corpus in ("timit", "buckeye") else None,
        annotation_csv=annotation_csv,
        textgrid_dir=textgrid_dir,
    )
    if not tokens:
        raise RuntimeError(
            f"No tokens found in {root}. "
            "Check STOPS, VOWELS, and annotation paths."
        )

    # --------------------------------------------------------
    # Group tokens by audio (file, or utterance slice of a recording).
    # Encode each only once.
    # --------------------------------------------------------

    tokens_by_audio = {}

    for tok in tokens:
        key = (tok.wav_path, tok.audio_start_s, tok.audio_end_s)
        tokens_by_audio.setdefault(key, []).append(tok)

    for (wav_path, a_start, a_end), audio_tokens in tqdm(
        tokens_by_audio.items(),
        desc=f"Encoding {corpus} {split_tag}",
    ):

        hidden = encoder.encode(load_audio(wav_path, start_s=a_start, end_s=a_end))

        for tok in audio_tokens:

            vec, n_inside = pool_segment(
                hidden,
                tok.start_s,
                tok.end_s,
            )

            feats.append(vec.astype(np.float32))

            rows.append({
                **asdict(tok),
                "n_frames": n_inside,
                "corpus": corpus,
            })

    # --------------------------------------------------------
    # Save dataset
    # --------------------------------------------------------

    if not feats:
        raise RuntimeError(
            "No acoustic features extracted. "
            "Check audio paths and token timestamps."
        )

    X = np.stack(feats)
    meta = pd.DataFrame(rows)

    joblib.dump((X, meta), cache)

    # np.save(out_dir / "features.npy", X)
    # meta.to_csv(out_dir / "metadata.csv", index=False)

    return X, meta


def labels(meta):
    """String labels; classifiers keep CLASSES order for probabilities."""

    y = meta["label"].to_numpy()

    unknown = set(y) - set(CLASSES)

    if unknown:
        raise ValueError(f"Unknown labels: {unknown}")

    return y
