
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
):
    """
    Returns:
        X: (n_tokens, n_layers+1, dim)
        meta: metadata DataFrame

    TIMIT:
        root = corpus directory
        split = train/test/dev

    Seoul:
        root = audio directory
        split = optional dataset identifier for caching
        annotation_csv = phoneme annotation CSV
    """

    if corpus != CORPUS_FORMAT:
        raise ValueError(
            f"Requested corpus '{corpus}' does not match "
            f"active config format '{CORPUS_FORMAT}'."
        )

    if corpus == "seoul" and annotation_csv is None:
        annotation_csv = "./seoul_corpus_meta/phonemes.csv"

    CACHE_DIR.mkdir(exist_ok=True, parents=True)

    tag = getattr(
        encoder, "model_name", MODEL_NAME
    ).replace("/", "__")

    cache = CACHE_DIR / f"{PRESET}_{corpus}_{split}_{tag}.joblib"

    if use_cache and cache.exists():
        return joblib.load(cache)

    feats = []
    rows = []

    # --------------------------------------------------------
    # Extract tokens using the appropriate corpus reader
    # --------------------------------------------------------

    tokens = find_tokens(
        root=root,
        split=split if corpus == "timit" else None,
        annotation_csv=annotation_csv,
    )
    if not tokens:
        raise RuntimeError(
            f"No tokens found in {root}. "
            "Check STOPS, VOWELS, and annotation paths."
        )

    # --------------------------------------------------------
    # Group tokens by audio file.
    # Encode each audio file only once.
    # --------------------------------------------------------

    tokens_by_audio = {}

    for tok in tokens:
        tokens_by_audio.setdefault(tok.wav_path, []).append(tok)

    for wav_path, audio_tokens in tqdm(
        tokens_by_audio.items(),
        desc=f"Encoding {corpus} {split}",
    ):

        hidden = encoder.encode(load_audio(wav_path))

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
