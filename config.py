"""Central settings. Edit here; everything else imports from this file.

Two presets share all the code:
    korean : lenis / fortis / aspirated (3-way), team-lucid/hubert-base-korean
    timit  : b / p (2-way), facebook/hubert-base-ls960
Pick one with the --preset flag of run_pipeline.py / sanity_check.py, or the
PIPELINE_PRESET environment variable (default: korean).

Corpus layout (TIMIT or TIMIT-like):  <root>/<SPLIT>/.../<speaker>/<utt>.{WAV,PHN,WRD}
with .PHN/.WRD lines '<start_sample> <end_sample> <label>'.

Korean = Seoul Corpus. Its phone labels were checked against the corpus's own
phoneme inventory: lenis p0, fortis pp, aspirated ph (labials only, to match
the /pu/ stimuli). The corpus has ONE label per stop (no separate closure or
VOT annotation): the segment comes from Viterbi alignment + hand correction.

WORD_INITIAL_ONLY can be overridden without editing this file:
    PIPELINE_WORD_INITIAL=true|false   (or --word-initial on the scripts)
"""
import hashlib
import json
import os
from pathlib import Path

PRESETS = {
    # ------------------------------------------------------------------
    "korean": dict(
        CORPUS_FORMAT="seoul",
        MODEL_NAME="team-lucid/hubert-base-korean",
        # category -> list of (closure label, release label)
        STOPS={
            "lenis":     ["p0"],     # /p/
            "fortis":    ["pp"],     # /p*/
            "aspirated": ["ph"],     # /ph/
        },
        CLASSES=["aspirated", "fortis", "lenis"],
        # Every vowel/glide-vowel label in the Seoul phoneme inventory.
        # ("oo" = ㅗ was missing before; "uu" was listed twice.)
        VOWELS={
            "ii", "ee", "aa", "xx", "vv", "oo", "uu",
            "ye", "ya", "yv", "yu", "yo",
            "wi", "we", "wa", "wv", "xi",
        },
        # f0 contrast lives word/phrase-initially (medial lenis stops are voiced)
        WORD_INITIAL_ONLY=True,
        # pair name -> (reference, modelled); GLM models P(modelled | ref or modelled).
        # Orientation matches the R code (glm models the 2nd alphabetical level).
        PAIRS={
            "for_len": ("fortis", "lenis"),
            "for_asp": ("aspirated", "fortis"),
            "len_asp": ("aspirated", "lenis"),
        },
        # L2: this Korean model judging the ENGLISH /pa/ continuum (b-p). The model only knows
        # Korean categories, so its decision is mapped onto the English contrast:
        #   voiced (/b/) = lenis, voiceless (/p/) = aspirated, fortis left out.
        # Left-out classes drop out the same way the third class does in the pairwise
        # Korean analysis: P(p) = p_asp / (p_len + p_asp), weighted by p_len + p_asp.
        # Override with run_pipeline.py --voiced / --voiceless (e.g. --voiceless fortis,aspirated).
        L2_VOICING_MAP={"b": ["lenis"], "p": ["aspirated"]},
        L2_PAIRS={"voicing": ("b", "p")},       # (reference, modelled), as the English human glm
    ),
    # ------------------------------------------------------------------
    "timit": dict(
        CORPUS_FORMAT="timit",
        MODEL_NAME="facebook/hubert-base-ls960",
        STOPS={
            "b": [("bcl", "b")],
            "p": [("pcl", "p")],
        },
        CLASSES=["b", "p"],
        # TIMIT vowels (incl. reduced and r-coloured ones)
        VOWELS={
            "iy", "ih", "eh", "ey", "ae", "aa", "aw", "ay", "ah", "ao", "oy",
            "ow", "uh", "uw", "ux", "er", "ax", "ix", "axr", "ax-h",
        },
        # Same as the original TIMIT pipeline. Note: with False, /p/ in /sp/
        # clusters (unaspirated) is included as 'p'.
        WORD_INITIAL_ONLY=True,
        # One pair: P(p | b or p) == P(p). Same as the paper's English glm,
        # where choice 1 = voiceless.
        PAIRS={"voicing": ("b", "p")},
    ),
}

PRESET = os.environ.get("PIPELINE_PRESET", "korean")
if PRESET not in PRESETS:
    raise ValueError(f"Unknown PIPELINE_PRESET '{PRESET}'; choose from {list(PRESETS)}")
_p = PRESETS[PRESET]

# --- model -------------------------------------------------------------
MODEL_NAME = _p["MODEL_NAME"]
SAMPLE_RATE = 16_000          # rate HuBERT expects; audio is resampled to this
# Waveform normalisation if the checkpoint ships no preprocessor_config.json.
# (If it does ship one, that file wins.) HuBERT-base models are normally trained
# without normalisation.
DO_NORMALIZE_FALLBACK = False

# --- corpus ------------------------------------------------------------
TRAIN_SPLIT = "TRAIN"
TEST_SPLIT = "TEST"
STOPS = _p["STOPS"]
CLASSES = _p["CLASSES"]       # fixed column order of probabilities
VOWELS = _p["VOWELS"]
REQUIRE_CLOSURE = True        # drop releases with no closure label before them
WORD_INITIAL_ONLY = _p["WORD_INITIAL_ONLY"]
_wi = os.environ.get("PIPELINE_WORD_INITIAL", "").strip().lower()
if _wi in ("true", "1", "yes"):
    WORD_INITIAL_ONLY = True
elif _wi in ("false", "0", "no"):
    WORD_INITIAL_ONLY = False
elif _wi:
    raise ValueError(f"PIPELINE_WORD_INITIAL must be true or false, got '{_wi}'")
CORPUS_FORMAT = _p["CORPUS_FORMAT"]


# --- analysis window ---------------------------------------------------
# Every unit = closure onset -> release end (= voicing onset) + exactly
# VOWEL_WINDOW_S of the following vowel, so the pooled vector carries f0 onset.
VOWEL_WINDOW_S = 0.040
# Drop corpus tokens whose vowel is shorter than the window (otherwise the
# fixed 40 ms would spill into the next segment).
REQUIRE_FULL_VOWEL_WINDOW = True

# --- cue weights (Schertz et al. style, one GLM per pair) --------------
RAW_CUES = ["vot", "f0", "closure"]          # raw stimulus columns
CUE_COLS = ["vot_z", "f0_z", "closure_z"]    # z-scored over the stimulus set
CUE_NAMES = ["vot", "f0", "closure"]         # output names, same order
PAIRS = _p["PAIRS"]
L2_VOICING_MAP = _p.get("L2_VOICING_MAP")     # None for presets without an L2 test
L2_PAIRS = _p.get("L2_PAIRS")

# --- misc --------------------------------------------------------------
CACHE_DIR = Path("cache")


def extraction_signature(model_name=None):
    """Short hash of everything that changes WHICH tokens are extracted or HOW
    they are pooled. It is part of the cache file name, so editing STOPS,
    VOWELS, the window, or the word-initial switch can never silently reuse
    stale cached features (no manual cache deletion needed)."""
    payload = dict(
        corpus=CORPUS_FORMAT,
        model=model_name or MODEL_NAME,
        stops={k: sorted(map(str, v)) for k, v in STOPS.items()},
        vowels=sorted(VOWELS),
        require_closure=REQUIRE_CLOSURE,
        word_initial_only=WORD_INITIAL_ONLY,
        vowel_window_s=VOWEL_WINDOW_S,
        require_full_vowel_window=REQUIRE_FULL_VOWEL_WINDOW,
    )
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha1(blob).hexdigest()[:10]
