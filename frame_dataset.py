"""Corpus tokens as FRAME SEQUENCES (for the DTW-based ABX), not pooled vectors.

Same tokens and the same frames as dataset.build_dataset (stop + 40 ms of vowel, frames whose
centres fall in the unit, nearest frame if none); only the averaging step is left out.

Storage: every token's frames are stacked into one array per corpus,
    F       (n_layers + 1, total_frames, dim)   float16
    offsets (n_tokens + 1,)                      token i = F[:, offsets[i]:offsets[i + 1]]
Cached in cache/ under its own name ("frames_"), so it never collides with the pooled cache.
"""
from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import CACHE_DIR, CORPUS_FORMAT, MODEL_NAME, PRESET, extraction_signature
from corpus import find_tokens
from encoder import load_audio
from pooling import segment_frames


def build_frame_dataset(root, split, encoder, corpus, annotation_csv=None, textgrid_dir=None,
                        use_cache=True):
    """-> (F, offsets, meta). Arguments as dataset.build_dataset."""
    if corpus != CORPUS_FORMAT:
        raise ValueError(f"corpus '{corpus}' does not match the active preset ('{CORPUS_FORMAT}')")
    CACHE_DIR.mkdir(exist_ok=True, parents=True)
    model_name = getattr(encoder, "model_name", MODEL_NAME)
    split_tag = split if corpus in ("timit", "buckeye") else "all"
    cache = CACHE_DIR / (f"frames_{PRESET}_{corpus}_{split_tag}_{model_name.replace('/', '__')}"
                         f"_{extraction_signature(model_name)}.joblib")
    if use_cache and cache.exists():
        print(f"[frames] cached: {cache}")
        return joblib.load(cache)

    tokens = find_tokens(root=root, split=split if corpus in ("timit", "buckeye") else None,
                         annotation_csv=annotation_csv, textgrid_dir=textgrid_dir)
    if not tokens:
        raise RuntimeError(f"No tokens found in {root}. Check STOPS, VOWELS, annotation paths.")

    by_audio = {}
    for tok in tokens:
        by_audio.setdefault((tok.wav_path, tok.audio_start_s, tok.audio_end_s), []).append(tok)

    chunks, rows = [], []
    for (wav_path, a_start, a_end), toks in tqdm(by_audio.items(), desc=f"Encoding frames {split_tag}"):
        hidden = encoder.encode(load_audio(wav_path, start_s=a_start, end_s=a_end))
        for tok in toks:
            fr, n_inside = segment_frames(hidden, tok.start_s, tok.end_s)
            chunks.append(fr.astype(np.float16))
            rows.append({**asdict(tok), "n_frames": n_inside, "n_frames_used": fr.shape[1],
                         "corpus": corpus})

    lengths = np.array([c.shape[1] for c in chunks])
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    F = np.concatenate(chunks, axis=1)
    meta = pd.DataFrame(rows)
    joblib.dump((F, offsets, meta), cache)
    return F, offsets, meta


def concat_frame_datasets(parts):
    """Join (F, offsets, meta) parts (e.g. TIMIT TRAIN + TEST) into one."""
    Fs, offs, metas, shift = [], [], [], 0
    for F, off, meta in parts:
        Fs.append(F)
        offs.append(off[:-1] + shift)
        shift += F.shape[1]
        metas.append(meta)
    offsets = np.concatenate(offs + [np.array([shift])]).astype(np.int64)
    return np.concatenate(Fs, axis=1), offsets, pd.concat(metas, ignore_index=True)
