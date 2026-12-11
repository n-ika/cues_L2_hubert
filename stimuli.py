"""Step 5: experimental stimuli (hand-annotated, cue values known by construction).

Expected CSV columns (one row per stimulus):
    wav          path to the audio file (absolute, or relative to --wav-dir)
    unit_start   closure onset, in seconds
    unit_end     voicing onset (= end of release+aspiration = vowel onset), in seconds
    vot          VOT value (e.g. ms)
    f0           onset f0 value (e.g. Hz)
    closure      closure duration value (e.g. ms)

The pooled window is [unit_start, unit_end + VOWEL_WINDOW_S): exactly the same
convention as the corpus tokens (closure + release + first 40 ms of the vowel),
so the classifier sees the same kind of window at test time.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from config import CUE_COLS, RAW_CUES, SAMPLE_RATE, VOWEL_WINDOW_S
from encoder import load_audio
from pooling import pool_segment

REQUIRED = ["wav", "unit_start", "unit_end", *RAW_CUES]


def load_stimulus_table(csv_path, wav_dir=None):
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Stimulus CSV is missing columns: {missing}")
    if wav_dir is not None:
        df["wav"] = df["wav"].apply(lambda p: str(Path(wav_dir) / p))
    df["window_end"] = df["unit_end"] + VOWEL_WINDOW_S
    return df


def add_standardized_cues(df):
    """z-score each raw cue over the whole stimulus set -> *_z columns.
    Same as the R code: (x - mean(x)) / sd(x), sd with n-1, computed on the
    full 3-way set before any pairwise subsetting."""
    df = df.copy()
    for raw, z in zip(RAW_CUES, CUE_COLS):
        sd = df[raw].std(ddof=1)
        if not np.isfinite(sd) or sd == 0:
            raise ValueError(f"Cue '{raw}' does not vary across stimuli; cannot estimate its weight.")
        df[z] = (df[raw] - df[raw].mean()) / sd
    return df


def encode_stimuli(df, encoder):
    """-> X (n_stimuli, n_layers+1, dim), time-averaged over each window."""
    feats = []
    for row in df.itertuples():
        wav = load_audio(row.wav)
        if row.window_end > len(wav) / SAMPLE_RATE + 1e-9:
            raise ValueError(f"{row.wav}: window ends at {row.window_end:.3f}s, past end of audio")
        hidden = encoder.encode(wav)
        vec, n_inside = pool_segment(hidden, row.unit_start, row.window_end)
        if n_inside == 0:
            print(f"[stimuli] warning: no frame centre inside window for {row.wav}")
        feats.append(vec.astype(np.float32))
    return np.stack(feats)
