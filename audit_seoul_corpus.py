"""
Audit Seoul corpus stop-token availability.

Counts:
1. All annotated stop occurrences.
2. Stops followed immediately by a vowel.
3. Stops followed by vowels >= VOWEL_WINDOW_S.
4. Word-initial eligible stops.
5. Final eligible tokens by category.

No audio loading or HuBERT encoding required.
"""

from collections import Counter, defaultdict
import argparse
import csv

from corpus import read_seoul_annotations, resolve_seoul_paths
from config import (
    STOPS,
    VOWELS,
    VOWEL_WINDOW_S,
    WORD_INITIAL_ONLY,
    REQUIRE_FULL_VOWEL_WINDOW,
)


CSV_PATH = "./seoul_corpus_meta/phonemes.csv"

def is_special_phone(phone):
    phone = phone.strip()
    return phone.startswith("<") or phone.endswith(">")


def load_annotations(path):
    grouped = defaultdict(list)

    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        required = {
            "utterance_id",
            "recording_id",
            "phoneme",
            "previous",
            "next",
            "word_position",
            "unit_start",
            "unit_end",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(f"Missing CSV columns: {missing}")

        for row in reader:
            row["phoneme"] = row["phoneme"].strip()
            row["word_position"] = row["word_position"].strip().lower()
            row["unit_start"] = float(row["unit_start"])
            row["unit_end"] = float(row["unit_end"])

            grouped[row["utterance_id"]].append(row)

    for utt_id in grouped:
        grouped[utt_id].sort(key=lambda x: x["unit_start"])

    return grouped


def audit(root="seoul_corpus_meta", annotation_csv=None, textgrid_dir=None):
    # same reader as the pipeline (both CSV layouts; TextGrid word boundaries)
    csv_path, _, tg_dir = resolve_seoul_paths(root, annotation_csv, textgrid_dir)
    grouped = read_seoul_annotations(csv_path, tg_dir)

    stop_to_class = {
        phone: label
        for label, phones in STOPS.items()
        for phone in phones
    }

    # Stage counters
    counts = {
        label: Counter()
        for label in STOPS
    }

    all_stop_phones = Counter()
    special_count = 0

    for utt_id, segs in grouped.items():

        for i, row in enumerate(segs):

            phone = row["phoneme"]

            if is_special_phone(phone):
                special_count += 1
                continue

            if phone not in stop_to_class:
                continue

            label = stop_to_class[phone]
            c = counts[label]

            c["all_stops"] += 1
            all_stop_phones[phone] += 1

            # Find immediately following annotation
            nxt = segs[i + 1] if i + 1 < len(segs) else None

            if nxt is None:
                continue

            if is_special_phone(nxt["phoneme"]):
                continue

            if nxt["phoneme"] not in VOWELS:
                continue

            c["followed_by_vowel"] += 1

            vowel_dur = (
                nxt["unit_end"] - nxt["unit_start"]
            )

            if (
                REQUIRE_FULL_VOWEL_WINDOW
                and vowel_dur < VOWEL_WINDOW_S
            ):
                continue

            c["vowel_long_enough"] += 1

            # Word-initial filtering
            word_initial = row["word_position"] in {"beg", "single"}   # same as the pipeline

            if WORD_INITIAL_ONLY and not word_initial:
                continue

            c["word_initial"] += 1
            c["final"] += 1

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("SEOUL CORPUS TOKEN AUDIT")
    print("=" * 75)

    print(f"\nUtterances: {len(grouped)}")
    print(f"Special annotation rows: {special_count}")
    print(f"Vowel window: {VOWEL_WINDOW_S * 1000:.0f} ms")
    print(f"Word-initial only: {WORD_INITIAL_ONLY}")
    print(f"Require full vowel window: {REQUIRE_FULL_VOWEL_WINDOW}")

    print("\nSTOP PHONE INVENTORY")
    print("-" * 75)

    for phone, count in all_stop_phones.most_common():
        print(f"{phone:12s} {count:8d}")

    print("\nFILTERING RESULTS BY CATEGORY")
    print("-" * 75)

    headers = [
        "Category",
        "All stops",
        "+ Vowel",
        "+ Duration",
        "+ Word initial",
    ]

    print(
        f"{headers[0]:14s}"
        f"{headers[1]:>12s}"
        f"{headers[2]:>12s}"
        f"{headers[3]:>12s}"
        f"{headers[4]:>17s}"
    )

    print("-" * 75)

    totals = Counter()

    for label in STOPS:

        c = counts[label]

        values = [
            c["all_stops"],
            c["followed_by_vowel"],
            c["vowel_long_enough"],
            c["final"],
        ]

        for key, value in zip(
            ["all_stops", "followed_by_vowel",
             "vowel_long_enough", "final"],
            values,
        ):
            totals[key] += value

        print(
            f"{label:14s}"
            f"{values[0]:12d}"
            f"{values[1]:12d}"
            f"{values[2]:12d}"
            f"{values[3]:17d}"
        )

    print("-" * 75)

    print(
        f"{'TOTAL':14s}"
        f"{totals['all_stops']:12d}"
        f"{totals['followed_by_vowel']:12d}"
        f"{totals['vowel_long_enough']:12d}"
        f"{totals['final']:17d}"
    )

    print("\n" + "=" * 75)
    print("FINAL TOKEN COUNTS")
    print("=" * 75)

    for label in STOPS:
        print(f"{label:14s}: {counts[label]['final']:6d}")

    print(f"\nTotal eligible tokens: {totals['final']}")

    if totals["final"]:
        print("\nClass proportions:")

        for label in STOPS:
            proportion = (
                counts[label]["final"] / totals["final"] * 100
            )
            print(f"{label:14s}: {proportion:6.2f}%")

    print("\nAudit complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-root", default="seoul_corpus_meta")
    ap.add_argument("--annotation-csv", default=None)
    ap.add_argument("--textgrid-dir", default=None)
    args = ap.parse_args()
    audit(args.corpus_root, args.annotation_csv, args.textgrid_dir)
