"""How well does each HuBERT layer keep two phonetic categories apart? ABX on corpus tokens.

For every category pair of the preset and every layer: ABX score (within- and across-speaker,
any vowel and same following vowel) with a speaker-bootstrap band, plus the graded distance gap.
See abx.py for the definitions. No classifier is involved.

    python run_abx.py --preset korean --corpus-root /path/to/seoul-corpus
    python run_abx.py --preset buckeye --corpus-root /path/to/buckeye/raw \
        --model team-lucid/hubert-base-korean --out-dir results_buckeye_korean_model/abx
    python plot_abx.py results_korean/abx
    python run_abx.py --from-cells results_korean/abx    # redo the summary table only

Unit = stop + 40 ms of vowel, the same frames the cue-weight pipeline averages (here they are
kept as a sequence). Buckeye / TIMIT: TRAIN and TEST speakers are pooled (no classifier, so
no split needed): the ABX uses every token.
Needs one encoding pass per corpus (frames are cached in cache/frames_*).
"""
import argparse
import os
import time
from pathlib import Path


def analyse(F, offsets, meta, pairs, out, device="cpu", n_boot=1000, min_speakers=5,
            budget=6e7, layers=None, seed=0):
    """Everything after encoding. F (n_layers+1, frames, dim); writes CSVs into `out`."""
    import numpy as np
    import pandas as pd
    import torch

    from abx import (abx_cells, distance_gap, dtw_distance_matrix, speaker_scores,
                     standardise_unit)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lab = meta["label"].to_numpy()
    spk = meta["speaker"].astype(str).to_numpy()
    vow = meta["vowel"].astype(str).to_numpy()
    used = np.isin(lab, sorted({c for p in pairs.values() for c in p}))
    if not used.all():                         # keep only tokens of categories in some pair
        idx = np.where(used)[0]
        lens = offsets[idx + 1] - offsets[idx]
        sel = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in idx])
        F, offsets = F[:, sel], np.concatenate([[0], np.cumsum(lens)])
        meta, lab, spk, vow = meta.iloc[idx].reset_index(drop=True), lab[idx], spk[idx], vow[idx]

    n_fr = offsets[1:] - offsets[:-1]
    counts = (meta.assign(n_frames_used=n_fr).groupby(["label", "vowel"])
              .agg(n=("label", "size"), n_speakers=("speaker", "nunique"),
                   mean_frames=("n_frames_used", "mean")).reset_index())
    counts.to_csv(out / "token_counts.csv", index=False)
    print(f"{len(lab)} tokens, {len(set(spk))} speakers: "
          + ", ".join(f"{c}={(lab == c).sum()}" for c in sorted(set(lab))))
    print(f"frames per token: median {np.median(n_fr):.0f}, max {n_fr.max()}; "
          f"tokens with no frame centre in the unit (nearest frame used): "
          f"{(meta['n_frames'] == 0).mean():.1%}")

    gap_rows, spk_rows, cell_parts = [], [], []
    for layer in (layers if layers is not None else range(F.shape[0])):
        t0 = time.time()
        U = standardise_unit(F[layer])
        D = dtw_distance_matrix(U, offsets, device=device, budget=budget)
        t1 = time.time()
        for name, (c1, c2) in pairs.items():
            cells = abx_cells(D, lab, spk, vow, c1, c2)
            if cells.empty:
                print(f"  layer {layer} {name}: no ABX cell")
                continue
            sp = speaker_scores(cells)
            base = dict(layer=layer, pair=name, cat_1=c1, cat_2=c2)
            spk_rows += [{**base, **r} for r in sp.to_dict("records")]
            cell_parts.append(cells.assign(**base))
            gap_rows += [{**base, **r} for r in
                         distance_gap(D, lab, spk, vow, c1, c2).to_dict("records")]
        del D
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"layer {layer}: DTW {t1 - t0:.0f} s, ABX {time.time() - t1:.0f} s")

    all_cells = pd.concat(cell_parts, ignore_index=True)
    abx = summarise_all(all_cells, n_boot=n_boot, seed=seed, min_speakers=min_speakers)
    abx.to_csv(out / "abx_by_layer.csv", index=False)
    pd.DataFrame(gap_rows).to_csv(out / "distance_by_layer.csv", index=False)
    pd.DataFrame(spk_rows).to_csv(out / "abx_speaker_scores.csv", index=False)
    all_cells.to_csv(out / "abx_cells.csv.gz", index=False)
    last = abx[abx["layer"] == abx["layer"].max()]
    print(f"\nlast layer ({last['layer'].iloc[0]}):")
    print(last[["pair", "condition", "matching", "abx", "ci_lo", "ci_hi", "n_speakers_min_dir",
                "sparse"]].round(3).to_string(index=False))
    print(f"\nwrote {out}/abx_by_layer.csv, distance_by_layer.csv, abx_speaker_scores.csv, "
          f"abx_cells.csv.gz, token_counts.csv")
    return abx


def summarise_all(cells, n_boot=1000, seed=0, min_speakers=5):
    """All cells (every layer and pair) -> abx_by_layer table. The same speaker draws serve
    every layer of a pair (same seed, same speakers), so the bands are comparable across layers."""
    import pandas as pd

    from abx import summarise_cells
    rows = []
    for (layer, pair, c1, c2), g in cells.groupby(["layer", "pair", "cat_1", "cat_2"], sort=False):
        sm = summarise_cells(g, n_boot=n_boot, seed=seed)
        rows += [dict(layer=layer, pair=pair, cat_1=c1, cat_2=c2, **r) for r in sm.to_dict("records")]
    abx = pd.DataFrame(rows)
    order = {p: i for i, p in enumerate(dict.fromkeys(cells["pair"]))}   # the preset's pair order
    abx = (abx.assign(_o=abx["pair"].map(order))
              .sort_values(["_o", "layer", "condition", "matching"], kind="stable")
              .drop(columns="_o"))
    abx["sparse"] = abx["n_speakers_min_dir"] < min_speakers
    return abx


def from_cells(folder, n_boot=1000, seed=0, min_speakers=5):
    """Recompute abx_by_layer.csv from a finished run's abx_cells.csv.gz (no encoding, CPU)."""
    import pandas as pd
    folder = Path(folder)
    cells = pd.read_csv(folder / "abx_cells.csv.gz", keep_default_na=False,
                        dtype={"speaker": str, "x_speaker": str, "vowel": str})
    abx = summarise_all(cells, n_boot=n_boot, seed=seed, min_speakers=min_speakers)
    abx.to_csv(folder / "abx_by_layer.csv", index=False)
    print(f"rewrote {folder / 'abx_by_layer.csv'} from {len(cells)} cells")
    return abx


def main(args):
    os.environ["PIPELINE_PRESET"] = args.preset     # config reads it at import time
    if args.word_initial:
        os.environ["PIPELINE_WORD_INITIAL"] = args.word_initial
    import torch

    from config import CORPUS_FORMAT, MODEL_NAME, PAIRS, TEST_SPLIT, TRAIN_SPLIT, WORD_INITIAL_ONLY
    from encoder import HubertEncoder
    from frame_dataset import build_frame_dataset, concat_frame_datasets

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    encoder = HubertEncoder(args.model or MODEL_NAME, device=device)
    print(f"preset={args.preset} model={encoder.model_name} device={device} "
          f"word_initial_only={WORD_INITIAL_ONLY} pairs={PAIRS}")
    splits = [TRAIN_SPLIT, TEST_SPLIT] if CORPUS_FORMAT in ("timit", "buckeye") else [TRAIN_SPLIT]
    parts = [build_frame_dataset(args.corpus_root, s, encoder, CORPUS_FORMAT,
                                 annotation_csv=args.annotation_csv, textgrid_dir=args.textgrid_dir)
             for s in splits]
    del encoder
    F, offsets, meta = concat_frame_datasets(parts) if len(parts) > 1 else parts[0]
    layers = [int(x) for x in args.layers.split(",")] if args.layers else None
    analyse(F, offsets, meta, PAIRS, args.out_dir, device=device, n_boot=args.n_boot,
            min_speakers=args.min_speakers, budget=args.budget, layers=layers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["korean", "buckeye", "timit"], default="korean")
    ap.add_argument("--corpus-root", default=None)
    ap.add_argument("--from-cells", default=None, metavar="DIR",
                    help="only recompute DIR/abx_by_layer.csv from DIR/abx_cells.csv.gz")
    ap.add_argument("--out-dir", default=None, help="default: results_<preset>/abx")
    ap.add_argument("--model", default=None, help="override the preset's HuBERT checkpoint")
    ap.add_argument("--n-boot", type=int, default=1000, help="speaker bootstrap draws (0 = none)")
    ap.add_argument("--min-speakers", type=int, default=5,
                    help="fewer speakers than this in either direction -> marked sparse (grey)")
    ap.add_argument("--budget", type=float, default=6e7,
                    help="DTW block size, in table cells (~12 bytes each on the GPU)")
    ap.add_argument("--layers", default=None, help="e.g. 0,6,12 (default: all)")
    ap.add_argument("--annotation-csv", default=None)
    ap.add_argument("--textgrid-dir", default=None)
    ap.add_argument("--word-initial", choices=["true", "false"], default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.from_cells:
        from_cells(a.from_cells, n_boot=a.n_boot, min_speakers=a.min_speakers)
        raise SystemExit
    if not a.corpus_root:
        ap.error("--corpus-root is required (unless --from-cells)")
    if a.out_dir is None:
        a.out_dir = f"results_{a.preset}/abx"
    main(a)
