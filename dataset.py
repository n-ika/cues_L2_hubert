"""Steps 1-3: encode the corpus, extract stop+40ms-vowel units, pool, cache."""
from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import CACHE_DIR, CLASSES, MODEL_NAME, PRESET
from corpus import find_tokens, iter_utterances
from encoder import load_audio
from pooling import pool_segment


def build_dataset(root, split, encoder, use_cache=True):
    """Returns X (n_tokens, n_layers+1, dim) and a metadata DataFrame."""
    CACHE_DIR.mkdir(exist_ok=True, parents=True)
    tag = getattr(encoder, "model_name", MODEL_NAME).replace("/", "__")
    cache = CACHE_DIR / f"{PRESET}_{split}_{tag}.joblib"
    if use_cache and cache.exists():
        return joblib.load(cache)

    feats, rows = [], []
    for phn, wav, wrd in tqdm(list(iter_utterances(root, split)), desc=f"corpus {split}"):
        tokens = find_tokens(phn, wav, wrd)
        if not tokens:
            continue
        hidden = encoder.encode(load_audio(wav))
        for tok in tokens:
            vec, n_inside = pool_segment(hidden, tok.start_s, tok.end_s)
            feats.append(vec.astype(np.float32))
            rows.append({**asdict(tok), "n_frames": n_inside})

    if not feats:
        raise RuntimeError(
            f"No tokens found in {root}/{split}. Check STOPS / VOWELS labels in config.py.")
    X, meta = np.stack(feats), pd.DataFrame(rows)
    joblib.dump((X, meta), cache)
    return X, meta


def labels(meta):
    """String labels; classifiers keep CLASSES order for their probabilities."""
    y = meta["label"].to_numpy()
    unknown = set(y) - set(CLASSES)
    if unknown:
        raise ValueError(f"Unknown labels {unknown}")
    return y
