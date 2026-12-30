
"""
Corpus annotation and stop-token extraction for TIMIT, Seoul and Buckeye.

TIMIT:
    Reads .PHN and .WRD annotations.
    Token = closure + release + VOWEL_WINDOW_S into following vowel.

Seoul:
    Reads phoneme annotations from CSV (rich or reduced layout, see below).
    Audio: per-utterance wavs named by utterance_id, or the corpus's recording
    files (flac/wav named by recording_id) cut into utterances.
    CSV timestamps are recording-relative; utterance_start is subtracted.
    Word-initial filtering uses the phrasal-word position (CSV word_position,
    or the TextGrid 'pWord.prono.' tier when the CSV has no word information).
    Stops have ONE label each: closure/burst/aspiration are not annotated
    separately (Viterbi alignment + hand correction, 10 ms grid).

Buckeye:
    Reads .phones / .words (xlabel). One label per stop; recordings cut into speech chunks.

All corpora produce the same Token dataclass.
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
    BUCKEYE_TEST_SPEAKERS,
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
    # Seoul only: audio is a long recording; encode just [audio_start_s, audio_end_s]
    # of wav_path. start_s/end_s above are then relative to audio_start_s.
    audio_start_s: float = None
    audio_end_s: float = None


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
# SEOUL: LAYOUT, TEXTGRIDS
# ============================================================
#
# Two CSV layouts are accepted (the corpus has circulated in both):
#
#   rich     utterance_start, utterance_end, recording_id, utterance_id,
#            utterance, phoneme, previous, next, word, word_position,
#            word_start, word_end, utterance_position, unit_start, unit_end
#
#   reduced  recording_id, utterance_id, utterance, phoneme, previous, next,
#            position, start, end       (+ utterances.csv, optional)
#            'position' is the position in the UTTERANCE, not the word, and
#            there is no word information, so word boundaries (needed when
#            WORD_INITIAL_ONLY) are read from the 'pWord.prono.' tier of the
#            recording's TextGrid.
#
# All times are recording-relative. Audio may be per-utterance wavs named by
# utterance_id, or the corpus's 10-minute recording files (flac/wav named by
# recording_id), from which each utterance is cut out by its start/end time.

SPECIAL_WORD_TIER = "pWord.prono."


def resolve_seoul_paths(root, annotation_csv=None, textgrid_dir=None):
    """Find (annotation csv, audio dir, TextGrid dir) from a corpus folder.

    root may be the corpus folder (phonemes.csv, sound-flac/, label-TextGrid/)
    or just a folder of audio, with annotation_csv given explicitly."""
    root = Path(root)
    csv_path = Path(annotation_csv) if annotation_csv else None
    if csv_path is None:
        for cand in (root / "phonemes.csv",
                     root / "seoul_corpus_meta" / "phonemes.csv",
                     Path("seoul_corpus_meta") / "phonemes.csv"):
            if cand.exists():
                csv_path = cand
                break
    if csv_path is None or not csv_path.exists():
        raise FileNotFoundError(
            "Seoul annotation CSV not found. Pass --annotation-csv, or put "
            "phonemes.csv in the corpus root (unzip seoul_corpus_meta/phonemes.csv.zip "
            "if that is what you have).")
    audio_root = root / "sound-flac" if (root / "sound-flac").is_dir() else root
    if textgrid_dir:
        tg_dir = Path(textgrid_dir)
    else:
        tg_dir = root / "label-TextGrid" if (root / "label-TextGrid").is_dir() else None
    return csv_path, audio_root, tg_dir


def _read_textgrid_text(path):
    raw = Path(path).read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig")


def read_word_intervals(textgrid_path, tier_name=SPECIAL_WORD_TIER):
    """[(start, end, text)] of the first interval tier called `tier_name`
    (the phrasal-word tier, in hangul as pronounced)."""
    text = _read_textgrid_text(textgrid_path)
    for block in re.split(r"\n\s*item \[\d+\]:", text)[1:]:
        m = re.search(r'name = "([^"]*)"', block)
        if not m or m.group(1) != tier_name:
            continue
        return [(float(a), float(b), t) for a, b, t in re.findall(
            r'xmin = ([\d.eE+-]+)\s+xmax = ([\d.eE+-]+)\s+text = "([^"]*)"', block)]
    raise ValueError(f"No tier '{tier_name}' in {textgrid_path}")


class _WordBoundaries:
    """Per-recording word start/end times -> word_position of a phone."""

    def __init__(self, textgrid_dir):
        self.dir = Path(textgrid_dir)
        self._cache = {}

    def _load(self, recording_id):
        if recording_id not in self._cache:
            path = self.dir / f"{recording_id}.TextGrid"
            if not path.exists():
                self._cache[recording_id] = None
            else:
                ivs = [iv for iv in read_word_intervals(path) if iv[2] and not is_special_phone(iv[2])]
                self._cache[recording_id] = (
                    {round(a, 4) for a, _, _ in ivs}, {round(b, 4) for _, b, _ in ivs})
        return self._cache[recording_id]

    def position(self, recording_id, start, end):
        bounds = self._load(recording_id)
        if bounds is None:
            return "unassigned"
        starts, ends = bounds
        is_beg, is_end = round(start, 4) in starts, round(end, 4) in ends
        if is_beg and is_end:
            return "single"
        if is_beg:
            return "beg"
        if is_end:
            return "final"
        return "mid"


# ============================================================
# SEOUL CSV READER
# ============================================================

def read_seoul_annotations(csv_path, textgrid_dir=None):
    """Read Seoul phoneme annotations (either layout) -> {utterance_id: [row, ...]}.

    Every row gets the keys the token extractor uses: phoneme, unit_start,
    unit_end, utterance_start, utterance_end, recording_id, utterance_id,
    word_position (beg / mid / final / single / unassigned)."""

    grouped = defaultdict(list)

    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])

        if "unit_start" in fields:
            layout = "rich"
            required = {"utterance_start", "utterance_end", "recording_id", "utterance_id",
                        "phoneme", "word_position", "unit_start", "unit_end"}
        elif {"start", "end"} <= fields:
            layout = "reduced"
            required = {"recording_id", "utterance_id", "phoneme", "start", "end"}
        else:
            raise ValueError(f"Unrecognised Seoul CSV columns: {sorted(fields)}")
        missing = required - fields
        if missing:
            raise ValueError(f"Missing columns in Seoul CSV ({layout} layout): {missing}")

        if layout == "reduced" and WORD_INITIAL_ONLY and textgrid_dir is None:
            raise ValueError(
                "This CSV has no word boundaries but WORD_INITIAL_ONLY is on. "
                "Pass --textgrid-dir (the label-TextGrid folder), or run with "
                "--word-initial false.")
        words = _WordBoundaries(textgrid_dir) if (layout == "reduced" and textgrid_dir) else None

        for row in reader:
            row["phoneme"] = row["phoneme"].strip()
            if layout == "reduced":
                row["unit_start"] = float(row["start"])
                row["unit_end"] = float(row["end"])
                row["word_position"] = (
                    words.position(row["recording_id"], row["unit_start"], row["unit_end"])
                    if words is not None and not is_special_phone(row["phoneme"])
                    else "unassigned")
            else:
                for col in ("utterance_start", "utterance_end", "unit_start", "unit_end"):
                    row[col] = float(row[col])
                row["word_position"] = row["word_position"].strip().lower()

            if row["unit_end"] < row["unit_start"]:
                raise ValueError(f"Invalid phoneme timestamps: {row}")

            grouped[row["utterance_id"]].append(row)

    for utt_id, segs in grouped.items():
        segs.sort(key=lambda x: x["unit_start"])
        if layout == "reduced":
            # an utterance spans exactly its first phone's start -> last phone's end
            u_start, u_end = segs[0]["unit_start"], max(r["unit_end"] for r in segs)
            for r in segs:
                r["utterance_start"], r["utterance_end"] = u_start, u_end
        else:
            starts = {row["utterance_start"] for row in segs}
            ends = {row["utterance_end"] for row in segs}
            if len(starts) != 1 or len(ends) != 1:
                raise ValueError(f"Inconsistent utterance boundaries for {utt_id}")

    return grouped


# ============================================================
# SEOUL AUDIO INDEX
# ============================================================

def build_seoul_wav_index(audio_root):
    """Index .wav and .flac files once, by lower-cased file stem.

    Either audio_root/<utterance_id>.wav (one file per utterance) or
    audio_root/<recording_id>.flac (the corpus's recording files) works."""

    root = Path(audio_root)

    if not root.exists():
        raise FileNotFoundError(f"Seoul audio directory does not exist: {root}")

    wav_index = defaultdict(list)

    for path in root.rglob("*"):
        if (path.is_file() and path.suffix.lower() in (".wav", ".flac")
                and not path.name.startswith("._")):
            wav_index[path.stem.casefold()].append(path)

    return wav_index


def _unique_match(key, wav_index):
    matches = wav_index.get(key.casefold(), [])
    if len(matches) > 1:
        raise ValueError(f"Multiple audio files found for {key}: {matches}")
    return matches[0] if matches else None


def find_seoul_audio(utterance_id, recording_id, wav_index):
    """-> (path, slice_start_s, slice_end_s) or None.
    slice_* are None when a per-utterance file exists (use the whole file);
    otherwise the utterance is cut out of the recording file by its times."""
    path = _unique_match(utterance_id, wav_index)
    if path is not None:
        return path, False
    path = _unique_match(recording_id, wav_index)
    if path is not None:
        return path, True
    return None


# ============================================================
# SEOUL TOKEN EXTRACTION
# ============================================================

def find_seoul_tokens(csv_path, audio_root, textgrid_dir=None):
    """
    Extract Seoul stop tokens.

    Timestamp conversion:
        recording-relative timestamp - utterance_start
        = utterance-relative timestamp (= relative to the audio that is encoded,
        whether that is an utterance wav or a slice of a recording file).

    Word-initial filtering:
        Uses the phrasal-word position (CSV word_position, or the TextGrid
        'pWord.prono.' tier for the reduced CSV), not utterance position.
    """

    grouped = read_seoul_annotations(csv_path, textgrid_dir)
    wav_index = build_seoul_wav_index(audio_root)

    release_to_label, _ = get_stop_mapping()

    tokens = []

    # Diagnostics.
    missing_recordings = set()
    candidate_stops = 0
    rejected_no_audio = 0
    rejected_no_vowel = 0
    rejected_short_vowel = 0
    rejected_noninitial = 0

    for utt_id, segs in grouped.items():

        if not any(r["phoneme"] in release_to_label for r in segs):
            continue

        recording_id = segs[0]["recording_id"]
        found = find_seoul_audio(utt_id, recording_id, wav_index)

        n_cand = sum(1 for r in segs if r["phoneme"] in release_to_label)
        candidate_stops += n_cand
        if found is None:
            missing_recordings.add(recording_id)
            rejected_no_audio += n_cand
            continue
        wav_path, is_recording_file = found

        # Explicit utterance boundary from the CSV.
        utterance_start = segs[0]["utterance_start"]
        utterance_end = segs[0]["utterance_end"]

        speaker = re.match(r"s\d+", recording_id).group()

        for i, row in enumerate(segs):

            phone = row["phoneme"]

            if is_special_phone(phone):
                continue

            if phone not in release_to_label:
                continue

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

            # Convert to utterance-relative timestamps.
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

            # Phrasal-word position (not utterance position).
            word_initial = row["word_position"] in {"beg", "single"}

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

                # Seoul has no separate closure annotation (one label per stop).
                closure_dur_s=0.0,
                release_dur_s=end - start,

                vowel=nxt["phoneme"],
                vowel_dur_s=vowel_dur,

                post_vowel_phone=post_vowel,
                word_initial=word_initial,

                audio_start_s=utterance_start if is_recording_file else None,
                audio_end_s=utterance_end if is_recording_file else None,
            ))

    # Diagnostics.
    print("\nSeoul token extraction summary")
    print("--------------------------------")
    print(f"Utterances in CSV:       {len(grouped)}")
    print(f"Candidate stops:         {candidate_stops}")
    print(f"Rejected: no audio:      {rejected_no_audio}"
          f"  ({len(missing_recordings)} recordings without audio)")
    print(f"Rejected: no vowel:      {rejected_no_vowel}")
    print(f"Rejected: short vowel:   {rejected_short_vowel}")
    print(f"Rejected: not word-init: {rejected_noninitial}")
    print(f"Final tokens:            {len(tokens)}")
    print(f"Number of speakers:      {len(set(t.speaker for t in tokens))}")
    print("--------------------------------\n")

    return tokens


# ============================================================
# BUCKEYE
# ============================================================
#
# Layout: <root>/<speaker>/<recording>/<recording>.{wav,phones,words}, e.g.
# raw/s12/s1201a/s1201a.phones (the folder given as root may be raw/ or its parent).
# .phones / .words: an xlabel header ending in a line '#', then one line per segment,
# '<END time> <colour> <label>' (a segment starts where the previous one ends).
# .words labels are 'word; citation phones; produced phones; POS'.
# Stops have ONE label each (closure + release), as in Seoul. Recordings are ~10 min of
# conversation, so they are encoded in stretches of speech cut at pauses (see below).
# Word-initial = the stop starts a word whose citation form also starts with it.
# Labels: '; *' = flagged by the transcribers (token dropped), '+1' and a trailing ';' are
# stripped. Upper-case labels, {..} and <..> are non-speech (SIL, IVER = interviewer, ...).

BUCKEYE_MIN_PAUSE_S = 0.25     # a non-speech stretch at least this long ends a chunk
BUCKEYE_MAX_CHUNK_S = 20.0     # longer chunks are split at an inner pause or word boundary
BUCKEYE_PAD_S = 0.10           # audio kept on each side of a chunk (taken from the pause)


def _read_xlabel(path):
    """-> [(start_s, end_s, label)] from a Buckeye .phones / .words file."""
    out, prev, body = [], 0.0, False
    for line in Path(path).read_text(encoding="latin-1").splitlines():
        if not body:
            body = line.strip() == "#"
            continue
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        try:
            end = float(parts[0])
        except ValueError:
            continue
        out.append((prev, end, parts[2].strip()))
        prev = end
    return out


def _buckeye_label(raw):
    """-> (label, flagged). 'p; *' -> ('p', True); 'iy+1' -> ('iy', False)."""
    flagged = "*" in raw
    lab = raw.split(";")[0].strip().split()[0] if raw.split(";")[0].strip() else ""
    return lab.replace("+1", ""), flagged


def _buckeye_nonspeech(lab):
    return (not lab) or lab[0] in "{<" or lab.isupper() or "EXCLUDE" in lab.upper()


def _buckeye_chunks(phones, word_starts):
    """Cut a recording into stretches of speech -> [(chunk_start, chunk_end)] (audio times)."""
    runs, cur = [], []
    for s, e, raw in phones:
        lab, _ = _buckeye_label(raw)
        if _buckeye_nonspeech(lab):
            if e - s >= BUCKEYE_MIN_PAUSE_S and cur:
                runs.append(cur)
                cur = []
            elif cur:
                cur.append((s, e, True))        # short pause inside speech
            continue
        cur.append((s, e, False))
    if cur:
        runs.append(cur)

    def split(run):
        a, b = run[0][0], run[-1][1]
        if b - a <= BUCKEYE_MAX_CHUNK_S:
            return [(a, b)]
        mid = (a + b) / 2
        inner = [(abs((s + e) / 2 - mid), k) for k, (s, e, pause) in enumerate(run) if pause]
        if inner:                                # split at the inner pause nearest the middle
            k = min(inner)[1]
            return split(run[:k]) + split(run[k + 1:])
        cands = [k for k, (s, _, _) in enumerate(run) if k > 0 and any(abs(s - w) < 0.003 for w in word_starts)]
        k = min(cands, key=lambda k: abs(run[k][0] - mid)) if cands else len(run) // 2
        return split(run[:k]) + split(run[k:])

    chunks = []
    for run in runs:
        while run and run[-1][2]:
            run = run[:-1]
        if run:
            chunks.extend(split(run))
    return chunks


def iter_buckeye_recordings(root):
    """Yield (speaker, recording, wav, phones, words) for every recording under root."""
    for ph in sorted(Path(root).rglob("*.phones")):
        wav = ph.with_suffix(".wav")
        wrd = ph.with_suffix(".words")
        if wav.exists() and wrd.exists():
            yield ph.parent.parent.name, ph.stem, wav, ph, wrd


def find_buckeye_tokens(root, speakers=None, verbose=True):
    """Stop tokens from Buckeye. speakers: set of speaker ids to keep (None = all)."""
    release_to_label, _ = get_stop_mapping()
    tokens = []
    n = dict(candidates=0, flagged=0, no_vowel=0, short_vowel=0, noninitial=0, chunk_edge=0,
             past_audio_end=0)
    for speaker, rec, wav, ph, wrd in iter_buckeye_recordings(root):
        if speakers is not None and speaker not in speakers:
            continue
        phones = _read_xlabel(ph)
        # Some recordings' labels run past the end of the wav (the audio is cut short; the
        # labels are aligned with it): units beyond the audio are dropped.
        audio_dur = sf.info(str(wav)).duration
        words = [(s, raw.split(";")) for s, _, raw in _read_xlabel(wrd)
                 if not _buckeye_nonspeech(raw.split(";")[0].strip())]
        ws = sorted(s for s, _ in words)
        # citation (dictionary) phones of the word starting at each time: a token counts as
        # word-initial only if the WORD starts with that stop too (drops "'bout" for "about")
        citation_first = {round(s, 3): (f[1].split()[0] if len(f) > 1 and f[1].split() else "")
                          for s, f in words}
        chunks = _buckeye_chunks(phones, ws)
        for i, (s, e, raw) in enumerate(phones):
            lab, flagged = _buckeye_label(raw)
            if lab not in release_to_label:
                continue
            n["candidates"] += 1
            if flagged:
                n["flagged"] += 1
                continue
            nxt = phones[i + 1] if i + 1 < len(phones) else None
            vlab, vflag = _buckeye_label(nxt[2]) if nxt else ("", True)
            if nxt is None or vflag or vlab not in VOWELS:
                n["no_vowel"] += 1
                continue
            vowel_dur = nxt[1] - nxt[0]
            if REQUIRE_FULL_VOWEL_WINDOW and vowel_dur < VOWEL_WINDOW_S:
                n["short_vowel"] += 1
                continue
            w0 = next((w for w in ws if abs(s - w) < 0.003), None)
            word_initial = w0 is not None and citation_first.get(round(w0, 3)) == lab
            if WORD_INITIAL_ONLY and not word_initial:
                n["noninitial"] += 1
                continue
            unit_end = e + VOWEL_WINDOW_S
            if unit_end > audio_dur:
                n["past_audio_end"] += 1
                continue
            ch = next(((a, b) for a, b in chunks if a - 1e-6 <= s and unit_end <= b + 1e-6), None)
            if ch is None:
                n["chunk_edge"] += 1
                continue
            a = max(0.0, ch[0] - BUCKEYE_PAD_S)
            b = min(ch[1] + BUCKEYE_PAD_S, audio_dur)
            tokens.append(Token(
                utt_id=f"{rec}_{ch[0]:.3f}",
                speaker=speaker,
                wav_path=str(wav),
                label=release_to_label[lab],
                start_s=s - a,
                release_end_s=e - a,
                end_s=unit_end - a,
                closure_dur_s=0.0,               # one label per stop (closure + release)
                release_dur_s=e - s,
                vowel=vlab,
                vowel_dur_s=vowel_dur,
                post_vowel_phone=_buckeye_label(phones[i + 2][2])[0] if i + 2 < len(phones) else "<end>",
                word_initial=word_initial,
                audio_start_s=a,
                audio_end_s=b,
            ))
    if verbose:
        print("\nBuckeye token extraction summary")
        print("--------------------------------")
        for k, v in n.items():
            print(f"{k + ':':24s} {v}")
        print(f"Final tokens:            {len(tokens)}")
        print(f"Number of speakers:      {len(set(t.speaker for t in tokens))}")
        print("--------------------------------\n")
    return tokens


# ============================================================
# CORPUS-INDEPENDENT INTERFACE
# ============================================================

def find_tokens(root, split=None, annotation_csv=None, textgrid_dir=None):
    """
    Extract tokens from the active corpus.

    TIMIT:
        root = TIMIT corpus directory
        split = train/test/dev

    Seoul:
        root = Seoul corpus folder (phonemes.csv, sound-flac/, label-TextGrid/)
               or an audio folder, with annotation_csv given explicitly
        annotation_csv = phoneme annotation CSV (optional if in root)
        textgrid_dir = label-TextGrid folder (needed for the reduced CSV)
    """

    if CORPUS_FORMAT == "seoul":

        csv_path, audio_root, tg_dir = resolve_seoul_paths(
            root, annotation_csv, textgrid_dir)

        return find_seoul_tokens(
            csv_path=csv_path,
            audio_root=audio_root,
            textgrid_dir=tg_dir,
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

    elif CORPUS_FORMAT == "buckeye":
        # Buckeye has no split of its own: TEST = the fixed held-out speakers
        # (BUCKEYE_TEST_SPEAKERS), TRAIN = everyone else, None = all speakers.
        test = set(BUCKEYE_TEST_SPEAKERS or [])
        if split is None:
            keep = None
        else:
            everyone = {spk for spk, *_ in iter_buckeye_recordings(root)}
            keep = test if str(split).upper() == "TEST" else everyone - test
        return find_buckeye_tokens(root, speakers=keep)

    else:
        raise ValueError(
            f"Unknown CORPUS_FORMAT: {CORPUS_FORMAT}"
        )
