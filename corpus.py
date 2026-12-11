"""Step 2: find stop tokens (config.STOPS) in TIMIT or a TIMIT-format corpus.

Each token = closure + release as ONE unit, extended by exactly VOWEL_WINDOW_S
(40 ms) into the following vowel so the pooled vector carries onset f0.
Only stops followed by a vowel are kept.
"""
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from config import (REQUIRE_CLOSURE, REQUIRE_FULL_VOWEL_WINDOW, STOPS,
                    VOWEL_WINDOW_S, VOWELS, WORD_INITIAL_ONLY)


@dataclass
class Token:
    utt_id: str
    speaker: str
    wav_path: str
    label: str              # one of config.CLASSES
    start_s: float          # closure onset
    release_end_s: float    # end of release/aspiration = vowel onset
    end_s: float            # release_end_s + VOWEL_WINDOW_S (window end)
    closure_dur_s: float
    release_dur_s: float
    vowel: str
    vowel_dur_s: float
    post_vowel_phone: str   # segment after the vowel (outside the window)
    word_initial: bool


def _sibling(path, exts):
    for ext in exts:
        cand = path.with_suffix(ext)
        if cand.exists():
            return cand
    return None


def read_segments(path):
    """.PHN / .WRD lines: '<start_sample> <end_sample> <label>'."""
    segs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 3:
            segs.append((int(parts[0]), int(parts[1]), parts[2]))
    return segs


def iter_utterances(root, split):
    """Yield (phn_path, wav_path, wrd_path) for every utterance in a split."""
    for phn in sorted((Path(root) / split).rglob("*")):
        if phn.suffix.lower() != ".phn":
            continue
        wav = _sibling(phn, (".wav", ".WAV"))
        if wav is None:
            continue
        yield phn, wav, _sibling(phn, (".wrd", ".WRD"))


def find_tokens(phn_path, wav_path, wrd_path=None):
    if WORD_INITIAL_ONLY and wrd_path is None:
        raise FileNotFoundError(
            f"WORD_INITIAL_ONLY=True but no .WRD file next to {phn_path}")
    # Sample indices are in the file's native rate (not necessarily 16 kHz).
    sr = sf.info(str(wav_path)).samplerate

    segs = read_segments(phn_path)
    word_starts = {s for s, _, _ in read_segments(wrd_path)} if wrd_path else set()

    release_to_label = {rel: lab for lab, pairs in STOPS.items() for _, rel in pairs}
    closure_of = {rel: clo for pairs in STOPS.values() for clo, rel in pairs}

    speaker = Path(phn_path).parent.name
    utt_id = f"{speaker}_{Path(phn_path).stem}"

    tokens = []
    for i, (s, e, phone) in enumerate(segs):
        if phone not in release_to_label:
            continue
        prev = segs[i - 1] if i > 0 else None
        has_closure = prev is not None and prev[2] == closure_of[phone]
        if REQUIRE_CLOSURE and not has_closure:
            continue

        nxt = segs[i + 1] if i + 1 < len(segs) else None
        if nxt is None or nxt[2] not in VOWELS:
            continue                                   # need a vowel for f0
        vowel_dur = (nxt[1] - nxt[0]) / sr
        if REQUIRE_FULL_VOWEL_WINDOW and vowel_dur < VOWEL_WINDOW_S:
            continue

        start = prev[0] if has_closure else s
        # Word-initial: the word starts at the closure, or at the release when
        # a closure is not required/present.
        word_initial = start in word_starts or s in word_starts
        if WORD_INITIAL_ONLY and not word_initial:
            continue

        tokens.append(Token(
            utt_id=utt_id,
            speaker=speaker,
            wav_path=str(wav_path),
            label=release_to_label[phone],
            start_s=start / sr,
            release_end_s=e / sr,
            end_s=e / sr + VOWEL_WINDOW_S,
            closure_dur_s=(s - start) / sr,
            release_dur_s=(e - s) / sr,
            vowel=nxt[2],
            vowel_dur_s=vowel_dur,
            post_vowel_phone=segs[i + 2][2] if i + 2 < len(segs) else "<end>",
            word_initial=word_initial,
        ))
    return tokens
