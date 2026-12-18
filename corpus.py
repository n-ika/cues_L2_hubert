
"""
Corpus annotation and stop-token extraction for TIMIT and Seoul.

TIMIT:
    Reads .PHN and .WRD annotations.
    Token = closure + release + VOWEL_WINDOW_S into following vowel.

Seoul:
    Reads phoneme annotations from CSV.
    Uses utterance-level WAV files named by utterance_id.
    CSV timestamps are recording-relative.
    Subtracts utterance_start to obtain utterance-WAV-relative timestamps.
    Word-initial filtering uses orthographic word_position.

Both corpora produce the same Token dataclass.
"""

from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
import csv
import re
import pandas as pd

import soundfile as sf

from config import (
    STOPS,
    VOWEL_WINDOW_S,
    VOWELS,
    WORD_INITIAL_ONLY,
    REQUIRE_CLOSURE,
    REQUIRE_FULL_VOWEL_WINDOW,
    CORPUS_FORMAT,
)


# ============================================================
# TOKEN STRUCTURE
# ============================================================

@dataclass
class Token:
    utt_id: str
    speaker: str
    wav_path: str
    label: str
    start_s: float
    release_end_s: float
    end_s: float
    closure_dur_s: float
    release_dur_s: float
    vowel: str
    vowel_dur_s: float
    post_vowel_phone: str
    word_initial: bool


# ============================================================
# SHARED HELPERS
# ============================================================

def is_special_phone(phone):
    """Identify non-phonemic annotations such as <SIL> or <IVER>."""
    phone = phone.strip()
    return phone.startswith("<") or phone.endswith(">")


def get_stop_mapping():
    """
    Convert STOPS into a common release-to-class mapping.

    Seoul:
        STOPS = {
            "lenis": ["p0"],
            "fortis": ["pp"],
            "aspirated": ["ph"],
        }

    TIMIT:
        STOPS = {
            "b": [("bcl", "b")],
            "p": [("pcl", "p")],
        }
    """
    release_to_label = {}
    closure_of = {}

    for label, entries in STOPS.items():
        for entry in entries:
            if isinstance(entry, str):
                release_to_label[entry] = label
            else:
                closure, release = entry
                release_to_label[release] = label
                closure_of[release] = closure

    return release_to_label, closure_of


# ============================================================
# TIMIT
# ============================================================

def _sibling(path, exts):
    for ext in exts:
        cand = path.with_suffix(ext)
        if cand.exists():
            return cand
    return None


def read_segments(path):
    """Read TIMIT .PHN or .WRD files."""
    segs = []

    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 3:
            segs.append((int(parts[0]), int(parts[1]), parts[2]))

    return segs


def iter_timit_utterances(root, split):
    """Yield (phn_path, wav_path, wrd_path) for TIMIT."""
    for phn in sorted((Path(root) / split).rglob("*")):
        if phn.suffix.lower() != ".phn":
            continue

        wav = _sibling(phn, (".wav", ".WAV"))
        if wav is None:
            continue

        yield phn, wav, _sibling(phn, (".wrd", ".WRD"))


def find_timit_tokens(phn_path, wav_path, wrd_path=None):
    """Extract stop tokens from one TIMIT utterance."""

    if WORD_INITIAL_ONLY and wrd_path is None:
        raise FileNotFoundError(
            f"WORD_INITIAL_ONLY=True but no .WRD file next to {phn_path}"
        )

    sr = sf.info(str(wav_path)).samplerate
    segs = read_segments(phn_path)

    word_starts = (
        {s for s, _, _ in read_segments(wrd_path)}
        if wrd_path else set()
    )

    release_to_label, closure_of = get_stop_mapping()

    speaker = Path(phn_path).parent.name
    utt_id = f"{speaker}_{Path(phn_path).stem}"

    tokens = []

    for i, (s, e, phone) in enumerate(segs):
        if phone not in release_to_label:
            continue

        prev = segs[i - 1] if i > 0 else None

        has_closure = (
            prev is not None
            and phone in closure_of
            and prev[2] == closure_of[phone]
        )

        if REQUIRE_CLOSURE and not has_closure:
            continue

        nxt = segs[i + 1] if i + 1 < len(segs) else None

        if nxt is None or nxt[2] not in VOWELS:
            continue

        vowel_dur = (nxt[1] - nxt[0]) / sr

        if REQUIRE_FULL_VOWEL_WINDOW and vowel_dur < VOWEL_WINDOW_S:
            continue

        start = prev[0] if has_closure else s

        word_initial = (
            start in word_starts or s in word_starts
        )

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
            post_vowel_phone=(
                segs[i + 2][2] if i + 2 < len(segs) else "<end>"
            ),
            word_initial=word_initial,
        ))

    return tokens


# ============================================================
# SEOUL CSV READER
# ============================================================

def read_seoul_annotations(csv_path):
    """
    Read Seoul phoneme annotations.

    Required columns:
        utterance_start, utterance_end, recording_id, utterance_id,
        utterance, phoneme, previous, next, word, word_position,
        word_start, word_end, utterance_position, unit_start, unit_end.

    All timestamps are recording-relative.
    """

    grouped = defaultdict(list)

    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        required = {
            "utterance_start",
            "utterance_end",
            "recording_id",
            "utterance_id",
            "phoneme",
            "previous",
            "next",
            "word_position",
            "unit_start",
            "unit_end",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Missing columns in Seoul CSV: {missing}"
            )

        for row in reader:
            row["phoneme"] = row["phoneme"].strip()
            row["previous"] = row["previous"].strip()
            row["next"] = row["next"].strip()

            row["word_position"] = (
                row["word_position"].strip().lower()
            )

            row["utterance_position"] = (
                row["utterance_position"].strip().lower()
            )

            for col in (
                "utterance_start",
                "utterance_end",
                "unit_start",
                "unit_end",
            ):
                row[col] = float(row[col])

            if row["unit_end"] < row["unit_start"]:
                raise ValueError(
                    f"Invalid phoneme timestamps: {row}"
                )

            grouped[row["utterance_id"]].append(row)
        

    for utt_id, segs in grouped.items():
        segs.sort(key=lambda x: x["unit_start"])

        starts = {row["utterance_start"] for row in segs}
        ends = {row["utterance_end"] for row in segs}

        if len(starts) != 1 or len(ends) != 1:
            raise ValueError(
                f"Inconsistent utterance boundaries for {utt_id}"
            )

    return grouped


# ============================================================
# SEOUL WAV INDEX
# ============================================================

def build_seoul_wav_index(audio_root):
    """
    Index WAV files once.

    Expected:
        audio_root/
            s01m16f1/
                s01m16f1_utt_0001.wav
                s01m16f1_utt_0004.wav
    """

    root = Path(audio_root)

    if not root.exists():
        raise FileNotFoundError(
            f"Seoul audio directory does not exist: {root}"
        )

    wav_index = defaultdict(list)

    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() == ".wav":
            wav_index[path.stem.casefold()].append(path)

    return wav_index


def find_seoul_wav(utterance_id, wav_index):
    """Find an utterance WAV by exact utterance ID."""

    matches = wav_index.get(utterance_id.casefold(), [])

    if not matches:
        return None

    if len(matches) > 1:
        raise ValueError(
            f"Multiple distinct WAV files found for "
            f"{utterance_id}: {matches}"
        )

    return matches[0]


# ============================================================
# SEOUL TOKEN EXTRACTION
# ============================================================

def find_seoul_tokens(csv_path, audio_root):
    """
    Extract Seoul stop tokens.

    Timestamp conversion:
        recording-relative timestamp - utterance_start
        = utterance-WAV-relative timestamp.

    Word-initial filtering:
        Uses orthographic word_position, not utterance_position.
    """

    grouped = read_seoul_annotations(csv_path)
    wav_index = build_seoul_wav_index(audio_root)

    release_to_label, _ = get_stop_mapping()

    tokens = []

    # Diagnostics.
    missing_audio = 0
    candidate_stops = 0
    rejected_no_vowel = 0
    rejected_short_vowel = 0
    rejected_noninitial = 0

    for utt_id, segs in grouped.items():

        wav_path = find_seoul_wav(utt_id, wav_index)

        if wav_path is None:
            print(f'missing wav file: {utt_id}')
            missing_audio += 1
            continue

        # Explicit utterance boundary from the CSV.
        utterance_start = segs[0]["utterance_start"]
        utterance_end = segs[0]["utterance_end"]

        recording_id = segs[0]["recording_id"]
        speaker = re.match(r"s\d+", recording_id).group()

        for i, row in enumerate(segs):

            phone = row["phoneme"]

            if is_special_phone(phone):
                continue

            if phone not in release_to_label:
                continue

            candidate_stops += 1

            # Immediately following annotated segment.
            nxt = segs[i + 1] if i + 1 < len(segs) else None

            if nxt is None or is_special_phone(nxt["phoneme"]):
                rejected_no_vowel += 1
                continue

            if nxt["phoneme"] not in VOWELS:
                rejected_no_vowel += 1
                continue

            # Vowel duration is already in seconds.
            vowel_dur = nxt["unit_end"] - nxt["unit_start"]

            if REQUIRE_FULL_VOWEL_WINDOW and vowel_dur < VOWEL_WINDOW_S:
                rejected_short_vowel += 1
                continue

            # Recording-relative phoneme timestamps.
            start_recording = row["unit_start"]
            end_recording = row["unit_end"]

            # Convert to utterance-WAV-relative timestamps.
            start = start_recording - utterance_start
            end = end_recording - utterance_start

            if start < -1e-6 or end < start:
                raise ValueError(
                    f"Invalid utterance-relative timestamps for {utt_id}: "
                    f"start={start}, end={end}"
                )

            start = max(0.0, start)

            if (
                start_recording < utterance_start - 1e-6
                or end_recording > utterance_end + 1e-6
            ):
                raise ValueError(
                    f"Phoneme falls outside utterance boundaries: {row}"
                )

            # Orthographic word position.
            word_position = row["word_position"]

            word_initial = word_position in {"beg", "single"}

            if WORD_INITIAL_ONLY and not word_initial:
                rejected_noninitial += 1
                continue

            post_vowel = (
                segs[i + 2]["phoneme"]
                if i + 2 < len(segs)
                else "<end>"
            )

            tokens.append(Token(
                utt_id=utt_id,
                speaker=speaker,
                wav_path=str(wav_path),
                label=release_to_label[phone],

                start_s=start,
                release_end_s=end,
                end_s=end + VOWEL_WINDOW_S,

                # Seoul has no separate closure annotation.
                closure_dur_s=0.0,
                release_dur_s=end - start,

                vowel=nxt["phoneme"],
                vowel_dur_s=vowel_dur,

                post_vowel_phone=post_vowel,
                word_initial=word_initial,
            ))

    print(tokens[:1])
    # Diagnostics.
    print("\nSeoul token extraction summary")
    print("--------------------------------")
    print(f"Utterances in CSV:       {len(grouped)}")
    print(f"Missing WAV files:       {missing_audio}")
    print(f"Candidate stops:         {candidate_stops}")
    print(f"Rejected: no vowel:      {rejected_no_vowel}")
    print(f"Rejected: short vowel:   {rejected_short_vowel}")
    print(f"Rejected: not word-init: {rejected_noninitial}")
    print(f"Final tokens:            {len(tokens)}")
    print(f"Number of speakers:      {len(set(t.speaker for t in tokens))}")
    print("--------------------------------\n")

    return tokens


# ============================================================
# CORPUS-INDEPENDENT INTERFACE
# ============================================================

def find_tokens(root, split=None, annotation_csv=None):
    """
    Extract tokens from the active corpus.

    TIMIT:
        root = TIMIT corpus directory
        split = train/test/dev

    Seoul:
        root = Seoul utterance WAV directory
        annotation_csv = phoneme annotation CSV
    """

    if CORPUS_FORMAT == "seoul":

        if annotation_csv is None:
            raise ValueError(
                "Seoul requires annotation_csv."
            )

        return find_seoul_tokens(
            csv_path=annotation_csv,
            audio_root=root,
        )

    elif CORPUS_FORMAT == "timit":

        if split is None:
            raise ValueError(
                "TIMIT requires a split, e.g. train or test."
            )

        tokens = []

        for phn, wav, wrd in iter_timit_utterances(root, split):
            tokens.extend(
                find_timit_tokens(phn, wav, wrd)
            )

        return tokens

    else:
        raise ValueError(
            f"Unknown CORPUS_FORMAT: {CORPUS_FORMAT}"
        )
