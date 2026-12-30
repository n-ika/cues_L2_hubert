"""L2 experience sweep: how do the Korean model's English /b/-/p/ cue weights change
with the amount of English it has learned?

Every "listener" here is the Korean HuBERT (layer by layer) plus a logistic regression
that says /b/ or /p/. What differs is only the data that regression was trained on:

  korean_only        0 English tokens. Trained on the Korean corpus only, with the Korean
                     categories mapped onto the English contrast (voiced = lenis,
                     voiceless = aspirated, fortis left out; config.L2_VOICING_MAP).
                     This is the "no L2 experience" anchor.
  english_only       n TIMIT /b/ /p/ tokens and nothing else (the L2 category is learned
                     from English alone). n = 25, 100, ..., all of TIMIT TRAIN.
  korean_plus_english  the same n TIMIT tokens ADDED to the mapped Korean tokens (the
                     learner keeps the L1 knowledge and adds English).

The dose is the number of English tokens, drawn at random from all TIMIT TRAIN speakers
(speakers mixed; both classes kept at TIMIT's own proportions, at least 2 of each). Each
dose below "all" is drawn `--draws` times, so the spread over draws shows how much an
accident of which tokens were seen matters. Same regularisation (--C) for every
condition, so conditions differ only in data.

Each fitted classifier then (1) judges the 147 English /pa/ stimuli and gets the same
fractional binomial GLM as everywhere else (pair 'voicing': reference b, models P(p)),
and (2) is scored on held-out TIMIT TEST speakers: that accuracy says whether the layer
has learned an English contrast at that dose, and gates the plots.

Run order (two processes, because config reads the preset at import):
    python encode_english_tokens.py --timit-root TIMIT --out results_korean_l2_dose/english_tokens_koreanhubert.joblib
    python run_l2_dose.py --preset korean --corpus-root <seoul> --stimuli-csv stim_eng/metadata.csv \
        --wav-dir stim_eng --english-tokens results_korean_l2_dose/english_tokens_koreanhubert.joblib \
        --out-dir results_korean_l2_dose
"""
import argparse
import os
import time
import warnings
from pathlib import Path


def parse_doses(text):
    out = []
    for t in text.split(","):
        t = t.strip().lower()
        if not t:
            continue
        out.append("all" if t == "all" else int(t))
    if not out:
        raise ValueError("no doses given")
    return out


def sample_tokens(y, n, rng, min_per_class=2):
    """Indices of n tokens drawn at random from all speakers, classes in the corpus'
    own proportions (rounded), at least `min_per_class` of each."""
    import numpy as np
    y = np.asarray(y)
    cls, counts = np.unique(y, return_counts=True)
    if n >= len(y):
        return np.arange(len(y))
    floor = np.minimum(min(min_per_class, n // len(cls)), counts)
    if n < len(cls):
        raise ValueError(f"need at least {len(cls)} tokens, got {n}")
    k = np.maximum(np.round(counts / counts.sum() * n).astype(int), floor)
    k = np.minimum(k, counts)
    while k.sum() > n:                                   # trim the biggest class above its floor
        i = np.argmax(np.where(k > floor, k, -1))
        k[i] -= 1
    while k.sum() < n:                                   # top up the most under-represented class
        i = np.argmax(np.where(k < counts, counts / counts.sum() * n - k, -np.inf))
        k[i] += 1
    return np.concatenate([rng.choice(np.where(y == c)[0], size=ki, replace=False)
                           for c, ki in zip(cls, k)])


def fit_layers(X_tr, y_tr, X_stim, X_te, y_te, C):
    """One standardise + logistic regression per layer. X_*: (n, n_layers+1, dim).
    Returns P(p) on the stimuli (n_stim, n_layers+1), and the held-out English balanced accuracy and
    AUC (/b/ vs /p/ on TIMIT TEST speakers) per layer."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    n_layers = X_tr.shape[1]
    P = np.zeros((X_stim.shape[0], n_layers))
    acc = np.zeros(n_layers)
    auc = np.full(n_layers, np.nan)
    for k in range(n_layers):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe = make_pipeline(StandardScaler(),
                                 LogisticRegression(C=C, class_weight="balanced", max_iter=3000))
            pipe.fit(X_tr[:, k, :], y_tr)
        ip = list(pipe.classes_).index("p")
        P[:, k] = pipe.predict_proba(X_stim[:, k, :])[:, ip]
        acc[k] = balanced_accuracy_score(y_te, pipe.predict(X_te[:, k, :]))
        if len(set(y_te)) == 2:
            auc[k] = roc_auc_score(np.asarray(y_te) == "p", pipe.predict_proba(X_te[:, k, :])[:, ip])
    return P, acc, auc


def build_conditions(doses, families, n_all, draws):
    """-> list of dicts: training, n_tokens, label, draws."""
    conds = [dict(training="korean_only", n_tokens=0, label="0", draws=1)]
    for fam in families:
        for d in doses:
            if d == 0:
                continue
            n = n_all if d == "all" or d >= n_all else d
            is_all = n == n_all
            conds.append(dict(training=fam, n_tokens=n, is_all=is_all,
                              label=f"all ({n:,})" if is_all else f"{n}",
                              draws=1 if is_all else draws))
    # a dose equal to 'all' twice (e.g. 4000 and all with n_all=3500) would duplicate
    seen, out = set(), []
    for c in conds:
        key = (c["training"], c["n_tokens"])
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def main(args):
    os.environ["PIPELINE_PRESET"] = args.preset
    if args.word_initial:
        os.environ["PIPELINE_WORD_INITIAL"] = args.word_initial
    import joblib
    import numpy as np
    import pandas as pd

    from config import (CORPUS_FORMAT, L2_PAIRS, L2_VOICING_MAP, MODEL_NAME, TRAIN_SPLIT)
    from cue_weights import weights_by_layer
    from dataset import build_dataset, labels
    from encoder import HubertEncoder
    from stimuli import add_standardized_cues, encode_stimuli, load_stimulus_table

    if not L2_VOICING_MAP:
        raise SystemExit(f"preset '{args.preset}' has no L2 mapping")
    mapping = {"b": args.voiced.split(",") if args.voiced else L2_VOICING_MAP["b"],
               "p": args.voiceless.split(",") if args.voiceless else L2_VOICING_MAP["p"]}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- English tokens (encoded with the Korean model by encode_english_tokens.py) -------
    eng = joblib.load(args.english_tokens)
    X_en, meta_en = eng["TRAIN"]
    X_te, meta_te = eng["TEST"]
    y_en, y_te = labels_en(meta_en), labels_en(meta_te)
    n_all = len(y_en)
    print(f"English tokens ({eng.get('model')}): TRAIN {n_all} "
          f"({', '.join(f'{c}={(y_en == c).sum()}' for c in ('b', 'p'))}, "
          f"{meta_en['speaker'].nunique()} speakers), TEST {len(y_te)} "
          f"({meta_te['speaker'].nunique()} speakers)")

    # --- Korean corpus tokens, relabelled with the mapping ----------------------------------
    encoder = HubertEncoder(args.model or MODEL_NAME, device=args.device)
    if eng.get("model") and eng["model"] != encoder.model_name:
        raise SystemExit(f"English tokens were encoded with {eng['model']} but this run uses "
                         f"{encoder.model_name}")
    X_ko, meta_ko = build_dataset(args.corpus_root, TRAIN_SPLIT, encoder, CORPUS_FORMAT, args.out_dir,
                                  annotation_csv=args.annotation_csv, textgrid_dir=args.textgrid_dir)
    y_ko_raw = labels(meta_ko)
    inv = {k: side for side, ks in mapping.items() for k in ks}
    keep = np.array([c in inv for c in y_ko_raw])
    X_base, y_base = X_ko[keep], np.array([inv[c] for c in y_ko_raw[keep]])
    print(f"Korean base tokens: {keep.sum()} of {len(keep)} (voiced={mapping['b']}, "
          f"voiceless={mapping['p']}; left out: {sorted(set(y_ko_raw) - set(inv))}); "
          f"b={(y_base == 'b').sum()}, p={(y_base == 'p').sum()}")
    if X_base.shape[1] != X_en.shape[1] or X_base.shape[2] != X_en.shape[2]:
        raise SystemExit("Korean and English features have different shapes (different model?)")

    # --- stimuli -----------------------------------------------------------------------------
    stim = add_standardized_cues(load_stimulus_table(args.stimuli_csv, args.wav_dir)).reset_index(drop=True)
    X_stim = encode_stimuli(stim, encoder)
    n_layers = X_stim.shape[1]

    # --- conditions ----------------------------------------------------------------------------
    doses = parse_doses(args.doses)
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    bad = set(families) - {"english_only", "korean_plus_english"}
    if bad:
        raise SystemExit(f"unknown family {bad}")
    conds = build_conditions(doses, families, n_all, args.draws)
    for ci, c in enumerate(conds):
        c["id"] = ci
    print("conditions:", [(c["training"], c["n_tokens"], c["draws"]) for c in conds])

    def run_task(c, draw):
        rng = np.random.default_rng([args.seed, c["id"], draw])
        if c["training"] == "korean_only":
            X_tr, y_tr = X_base, y_base
        else:
            idx = sample_tokens(y_en, c["n_tokens"], rng)
            Xe, ye = X_en[idx], y_en[idx]
            if c["training"] == "english_only":
                X_tr, y_tr = Xe, ye
            else:
                X_tr, y_tr = np.concatenate([X_base, Xe]), np.concatenate([y_base, ye])
        P, acc, auc = fit_layers(X_tr, y_tr, X_stim, X_te, y_te, args.C)
        return c["id"], draw, P, acc, auc, len(y_tr)

    tasks = [(c, d) for c in conds for d in range(c["draws"])]
    t0 = time.time()
    print(f"fitting {len(tasks)} classifier sets x {n_layers} layers (C={args.C}) ...")
    results = joblib.Parallel(n_jobs=args.n_jobs or 1, verbose=0)(
        joblib.delayed(run_task)(c, d) for c, d in tasks)
    print(f"done in {time.time() - t0:.0f}s")

    # --- tables --------------------------------------------------------------------------------
    by_id = {c["id"]: c for c in conds}
    w_rows, a_rows, mean_p = [], [], {}
    for cid, draw, P, acc, auc, n_train in results:
        c = by_id[cid]
        meta = dict(training=c["training"], n_tokens=c["n_tokens"], dose_label=c["label"],
                    draw=draw, n_train_total=n_train)
        long_df = pd.concat([stim.assign(layer=k, p_b=1 - P[:, k], p_p=P[:, k])
                             for k in range(n_layers)], ignore_index=True)
        w = weights_by_layer(long_df, pairs=L2_PAIRS)
        for k, v in meta.items():
            w[k] = v
        w_rows.append(w)
        a_rows.append(pd.DataFrame({"layer": range(n_layers), "english_test_bal_acc": acc,
                                     "english_test_auc": auc, **meta}))
        mean_p.setdefault(cid, []).append(P)

    weights = pd.concat(w_rows, ignore_index=True)
    weights["voiced_classes"] = ",".join(mapping["b"])
    weights["voiceless_classes"] = ",".join(mapping["p"])
    weights.to_csv(out / "cue_weights_by_dose.csv", index=False)
    accuracy = pd.concat(a_rows, ignore_index=True)
    accuracy.to_csv(out / "dose_accuracy.csv", index=False)

    dec = []
    for cid, Ps in mean_p.items():
        c, Pm = by_id[cid], np.mean(Ps, axis=0)
        dec.append(pd.concat([stim.assign(layer=k, p_b=1 - Pm[:, k], p_p=Pm[:, k], training=c["training"],
                                          n_tokens=c["n_tokens"], dose_label=c["label"])
                              for k in range(n_layers)], ignore_index=True))
    pd.concat(dec, ignore_index=True).to_csv(out / "dose_decisions_mean.csv", index=False)

    group = ["training", "n_tokens", "dose_label", "layer"]
    merged = weights.merge(accuracy[group + ["draw", "english_test_bal_acc"]], on=group + ["draw"])
    num = [c for c in ("vot", "f0", "closure", "share_vot", "share_f0", "share_closure",
                       "dev_explained", "english_test_bal_acc") if c in merged.columns]
    summ = merged.groupby(group)[num].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index().merge(
        merged.groupby(group)["draw"].nunique().rename("n_draws").reset_index(), on=group)
    summ.sort_values(["training", "n_tokens", "layer"]).to_csv(out / "dose_summary.csv", index=False)

    best = accuracy.groupby(["training", "n_tokens", "layer"])["english_test_bal_acc"].mean().reset_index()
    print("\nEnglish held-out balanced accuracy (mean over draws), best layer per condition:")
    print(best.loc[best.groupby(["training", "n_tokens"])["english_test_bal_acc"].idxmax()]
          .round(3).to_string(index=False))
    print(f"\nwrote {out}/cue_weights_by_dose.csv, dose_accuracy.csv, dose_summary.csv, dose_decisions_mean.csv")


def labels_en(meta):
    import numpy as np
    y = meta["label"].to_numpy()
    bad = set(y) - {"b", "p"}
    if bad:
        raise ValueError(f"English tokens must be b/p, found {bad}")
    return np.asarray(y)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="korean", choices=["korean"])
    ap.add_argument("--corpus-root", required=True, help="Seoul corpus folder (its encoded tokens are cached)")
    ap.add_argument("--stimuli-csv", required=True, help="stim_eng/metadata.csv")
    ap.add_argument("--wav-dir", default=None)
    ap.add_argument("--english-tokens", required=True, help="joblib from encode_english_tokens.py")
    ap.add_argument("--out-dir", default="results_korean_l2_dose")
    ap.add_argument("--doses", default="0,25,100,400,all",
                    help="English tokens learned, comma separated; 'all' = all TIMIT TRAIN tokens")
    ap.add_argument("--families", default="english_only,korean_plus_english",
                    help="english_only: English tokens only; korean_plus_english: added to the mapped Korean tokens")
    ap.add_argument("--draws", type=int, default=10, help="random draws per dose below 'all'")
    ap.add_argument("--C", type=float, default=0.01,
                    help="inverse regularisation, the same for every condition (0.01 is what CV picked "
                         "for most layers of the Korean classifier)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--annotation-csv", default=None)
    ap.add_argument("--textgrid-dir", default=None)
    ap.add_argument("--word-initial", choices=["true", "false"], default=None)
    ap.add_argument("--voiced", default=None, help="Korean class(es) counted as /b/ (default: lenis)")
    ap.add_argument("--voiceless", default=None, help="Korean class(es) counted as /p/ (default: aspirated)")
    main(ap.parse_args())
