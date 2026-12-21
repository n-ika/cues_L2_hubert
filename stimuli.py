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


def add_standardized_cues(df, rel_tol=1e-9):
    """z-score each raw cue over the whole stimulus set -> *_z columns.
    Same as the R code: (x - mean(x)) / sd(x), sd with n-1, computed on the
    full 3-way set before any pairwise subsetting.

    A cue that does not vary (e.g. closure in the Beer/Pier set) cannot have a
    weight. It is detected from the RANGE, not from sd == 0: the sd of a column
    of identical floats is ~1e-19 (rounding in the mean), not 0, so an sd test
    lets it through and z-scoring turns it into a constant ~0.99 column that is
    collinear with the intercept (arbitrary betas). Such a cue gets NaN in its
    *_z column; cue_weights.py leaves it out of the GLM and reports NaN, like
    the paper's R code (cdur_norm = 0 where closure was not manipulated)."""
    df = df.copy()
    constant = []
    for raw, z in zip(RAW_CUES, CUE_COLS):
        x = df[raw].astype(float)
        spread = x.max() - x.min()
        if not np.isfinite(spread) or spread <= rel_tol * max(abs(x).max(), 1e-12):
            constant.append(raw)
            df[z] = np.nan
            continue
        df[z] = (x - x.mean()) / x.std(ddof=1)
    if constant:
        print(f"[stimuli] cue(s) {constant} do not vary across stimuli: left out of "
              f"the cue-weight GLMs (weights reported as NaN)")
    if len(constant) == len(RAW_CUES):
        raise ValueError("None of the cues varies across stimuli; cannot estimate any weight.")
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
