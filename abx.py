"""ABX discrimination between two phonetic categories in one HuBERT layer (no classifier).

In words
--------
Each token is the sequence of HuBERT frames of its unit (stop + 40 ms of vowel). Two tokens are
compared by aligning their frames with dynamic time warping (DTW): the frame-to-frame distance
is the angle between the two frame vectors (0 = same direction, 1 = opposite), and the token
distance is the average frame distance along the best alignment path.

ABX: A and X are tokens of the same category, B a token of the other category. The trial is a
hit if X is closer to A than to B (a tie counts half). The score is the proportion of hits:
50% = the layer cannot tell the categories apart, 100% = it always can.

  within-speaker  A, B and X all from the same speaker.
  across-speaker  A and B from one speaker, X from a different speaker.
  matching "all"         any following vowel.
  matching "same_vowel"  A, B and X are all followed by the same vowel.

Averaging (as in the ZeroSpeech / Libri-light ABX): all trials of one cell are averaged first,
a cell being (direction, speaker of A and B, [speaker of X], [vowel]); then over X-speakers, then
over vowels, then over speakers; the two directions (X from category 1, X from category 2)
are averaged last. No weighting by token counts, so plain >> fortis does not tilt the score.

A cell needs at least 2 tokens of X's category (within-speaker; A and X must differ) or 1
(across-speaker), and at least 1 of the other. Cells that cannot form a trial are skipped;
the number of speakers that contributed is reported.

Before any distance, each dimension is z-scored over all frames of the corpus tokens in that
layer, so the large common offset of HuBERT vectors does not make every angle ~ 0.

Pure numpy / torch; no config import.
"""
import math
import warnings

import numpy as np
import pandas as pd
import torch


# --------------------------------------------------------------------------- distances
def standardise_unit(Fl):
    """(total_frames, dim) -> z-scored per dimension, then each frame scaled to length 1."""
    Fl = Fl.astype(np.float32)
    mu, sd = Fl.mean(0), Fl.std(0)
    Z = (Fl - mu) / np.where(sd < 1e-8, 1.0, sd)
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / np.where(n < 1e-12, 1.0, n)


def _padded(U, offsets, idx, device):
    """Frames of tokens idx -> (len(idx), Lmax, dim) zero-padded, and their lengths."""
    lens = offsets[idx + 1] - offsets[idx]
    L = int(lens.max())
    out = np.zeros((len(idx), L, U.shape[1]), np.float32)
    for k, i in enumerate(idx):
        out[k, :lens[k]] = U[offsets[i]:offsets[i + 1]]
    return torch.from_numpy(out).to(device), torch.from_numpy(lens).to(device)


def _dtw_block(Ur, lr, Uc, lc):
    """DTW between every row token and every column token. -> (R, C) path-averaged distance."""
    R, L1, _ = Ur.shape
    C, L2, _ = Uc.shape
    cos = torch.einsum("rid,cjd->rcij", Ur, Uc).clamp_(-1.0, 1.0)
    d = torch.arccos(cos).div_(math.pi)                         # (R, C, L1, L2), in [0, 1]
    inf = torch.tensor(float("inf"), device=d.device)
    cost = torch.full((R, C, L1 + 1, L2 + 1), float("inf"), device=d.device)
    plen = torch.zeros((R, C, L1 + 1, L2 + 1), device=d.device)
    cost[:, :, 0, 0] = 0.0
    # anti-diagonals: every cell (i, j) with i + j = k depends only on diagonals k-1 and k-2
    for k in range(2, L1 + L2 + 1):
        i = torch.arange(max(1, k - L2), min(L1, k - 1) + 1, device=d.device)
        j = k - i
        cand = torch.stack([cost[:, :, i - 1, j], cost[:, :, i - 1, j - 1], cost[:, :, i, j - 1]], -1)
        lens = torch.stack([plen[:, :, i - 1, j], plen[:, :, i - 1, j - 1], plen[:, :, i, j - 1]], -1)
        best, arg = cand.min(-1)
        cost[:, :, i, j] = d[:, :, i - 1, j - 1] + best
        plen[:, :, i, j] = torch.gather(lens, -1, arg.unsqueeze(-1)).squeeze(-1) + 1
    ri = lr.view(R, 1).expand(R, C)
    ci = lc.view(1, C).expand(R, C)
    rr = torch.arange(R, device=d.device).view(R, 1).expand(R, C)
    cc = torch.arange(C, device=d.device).view(1, C).expand(R, C)
    out = cost[rr, cc, ri, ci] / plen[rr, cc, ri, ci]
    return torch.where(torch.isfinite(out), out, inf)


def dtw_distance_matrix(U, offsets, device="cpu", budget=6e7, block=None):
    """Symmetric (n_tokens, n_tokens) DTW distance matrix (torch, float32, on `device`).

    Tokens are sorted by length so a block pads little; the block size is chosen so that one
    block's DTW table holds about `budget` numbers (raise it on a big GPU).
    """
    n = len(offsets) - 1
    lens = offsets[1:] - offsets[:-1]
    order = np.argsort(lens, kind="stable")
    D = torch.empty((n, n), dtype=torch.float32, device=device)
    # blocks of consecutive (length-sorted) tokens; a block of b tokens whose longest has L
    # frames satisfies b^2 (L+1)^2 <= budget, so any pair of blocks does too
    starts, s = [], 0
    while s < n:
        if block:
            b = min(block, n - s)
        else:
            b = n - s
            while b > 1 and (b * (lens[order[s + b - 1]] + 1)) ** 2 > budget:
                b = max(1, min(b - 1, int(math.sqrt(budget) / (lens[order[s + b - 1]] + 1))))
        starts.append((s, s + b))
        s += b
    for bi, (r0, r1) in enumerate(starts):
        Ur, lr = _padded(U, offsets, order[r0:r1], device)
        for (c0, c1) in starts[bi:]:
            Uc, lc = _padded(U, offsets, order[c0:c1], device)
            blk = _dtw_block(Ur, lr, Uc, lc)
            ri = torch.from_numpy(order[r0:r1]).to(device)
            ci = torch.from_numpy(order[c0:c1]).to(device)
            D[ri.view(-1, 1), ci.view(1, -1)] = blk
            D[ci.view(-1, 1), ri.view(1, -1)] = blk.T
    return D


# --------------------------------------------------------------------------- ABX
def _x_scores(D, X, A, B, exclude_self):
    """Per X token: proportion of (a, b) pairs with d(a, x) < d(b, x), ties 1/2.
    X, A, B: index tensors. exclude_self: X is a subset of A and a == x is not a trial."""
    dA = D[X.view(-1, 1), A.view(1, -1)]                            # (nx, na)
    dB = torch.sort(D[X.view(-1, 1), B.view(1, -1)], dim=1).values  # (nx, nb)
    nb = dB.shape[1]
    less = torch.searchsorted(dB, dA.contiguous(), right=False)
    leq = torch.searchsorted(dB, dA.contiguous(), right=True)
    hits = (nb - leq) + 0.5 * (leq - less)           # b's farther than a (+ half the ties)
    if exclude_self:
        same = X.view(-1, 1) == A.view(1, -1)
        hits = hits.masked_fill(same, 0.0)
        n_a = A.numel() - same.sum(1)
    else:
        n_a = torch.full((X.numel(),), A.numel(), device=D.device)
    return hits.sum(1) / (n_a * nb)


def abx_cells(D, labels, speakers, vowels, cat1, cat2):
    """All ABX cells for one category pair. -> DataFrame with one row per
    (condition, matching, direction, speaker[, x_speaker][, vowel]) and its score."""
    dev = D.device
    labels, speakers, vowels = map(np.asarray, (labels, speakers, vowels))
    spk_names, spk_code = np.unique(speakers, return_inverse=True)
    rows = []
    for matching in ("all", "same_vowel"):
        ctx = vowels if matching == "same_vowel" else np.full(len(labels), "")
        for ca, cb in ((cat1, cat2), (cat2, cat1)):
            direction = f"X={ca}"
            for v in np.unique(ctx):
                inv = ctx == v
                for s in np.unique(speakers[inv]):
                    A_np = np.where(inv & (speakers == s) & (labels == ca))[0]
                    B_np = np.where(inv & (speakers == s) & (labels == cb))[0]
                    if len(A_np) < 1 or len(B_np) < 1:
                        continue
                    A = torch.from_numpy(A_np).to(dev)
                    B = torch.from_numpy(B_np).to(dev)
                    base = dict(matching=matching, direction=direction, speaker=s, vowel=v)
                    if len(A_np) >= 2:                                   # within-speaker
                        sc = _x_scores(D, A, A, B, exclude_self=True)
                        rows.append({**base, "condition": "within", "x_speaker": s,
                                     "score": float(sc.mean()), "n_x": len(A_np),
                                     "n_a": len(A_np) - 1, "n_b": len(B_np)})
                    X_np = np.where(inv & (speakers != s) & (labels == ca))[0]   # across-speaker
                    if len(X_np):
                        sc = _x_scores(D, torch.from_numpy(X_np).to(dev), A, B,
                                       exclude_self=False).cpu().numpy()
                        code = spk_code[X_np]
                        cnt = np.bincount(code, minlength=len(spk_names))
                        tot = np.bincount(code, weights=sc, minlength=len(spk_names))
                        for t in np.nonzero(cnt)[0]:
                            rows.append({**base, "condition": "across", "x_speaker": spk_names[t],
                                         "score": float(tot[t] / cnt[t]), "n_x": int(cnt[t]),
                                         "n_a": len(A_np), "n_b": len(B_np)})
    return pd.DataFrame(rows)


def speaker_scores(cells):
    """Cells -> one score per (condition, matching, direction, speaker): mean over X-speakers,
    then over vowels (the speaker is the speaker of A and B)."""
    keys = ["condition", "matching", "direction", "speaker"]
    per_v = cells.groupby(keys + ["vowel"], as_index=False)["score"].mean()
    return per_v.groupby(keys, as_index=False).agg(score=("score", "mean"),
                                                   n_vowels=("vowel", "nunique"))


def _direction_scores(g, spk_index, Wall):
    """Cells of one (condition, matching, direction) -> score per draw, following the averaging
    order: X-speakers t (weighted by how often t was drawn), then vowels, then speakers s
    (weighted by how often s was drawn). Wall: (n_draws, n_speakers) draw counts."""
    from scipy import sparse
    s_code = spk_index.get_indexer(g["speaker"].astype(str))
    t_code = spk_index.get_indexer(g["x_speaker"].astype(str))
    k_code, k_keys = pd.factorize(pd.MultiIndex.from_arrays([s_code, g["vowel"].astype(str)]))
    n_k, n_s = len(k_keys), len(spk_index)
    S = sparse.csr_matrix((g["score"].to_numpy(float), (k_code, t_code)), shape=(n_k, n_s))
    I = sparse.csr_matrix((np.ones(len(g)), (k_code, t_code)), shape=(n_k, n_s))
    num = np.asarray((S @ Wall.T).T)                    # (draws, n_k)
    den = np.asarray((I @ Wall.T).T)
    valid = den > 0
    cell_v = np.where(valid, num / np.where(valid, den, 1), 0.0)
    k_s = np.array([k[0] for k in k_keys])               # speaker s of each (s, vowel)
    Ks = sparse.csr_matrix((np.ones(n_k), (np.arange(n_k), k_s)), shape=(n_k, n_s))
    tot_s = np.asarray(Ks.T @ cell_v.T).T                # (draws, n_s) sum over vowels
    cnt_s = np.asarray(Ks.T @ valid.T.astype(float)).T
    ok = cnt_s > 0
    spk = np.where(ok, tot_s / np.where(ok, cnt_s, 1), 0.0)
    w = Wall * ok
    wsum = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(wsum > 0, (w * spk).sum(1) / wsum, np.nan)


def summarise_cells(cells, n_boot=1000, seed=0, ci=0.95):
    """Cells -> one row per (condition, matching): ABX score (averaged as described at the top;
    the two directions last) and a 95% speaker-bootstrap band.

    Bootstrap: speakers are drawn with replacement; a drawn speaker counts as often as it was
    drawn BOTH as speaker of A and B and as speaker of X (two-way: variation between X speakers
    is in the band too). One draw serves every condition, direction and, given the same cells'
    speakers, every layer."""
    spk_index = pd.Index(sorted(set(cells["speaker"].astype(str)) | set(cells["x_speaker"].astype(str))))
    n = len(spk_index)
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, n))
    if n_boot:
        draws = rng.integers(0, n, size=(n_boot, n))
        np.add.at(W, (np.repeat(np.arange(n_boot), n), draws.ravel()), 1)
    Wall = np.vstack([np.ones((1, n)), W])                # row 0 = the data itself
    spk = speaker_scores(cells)
    out = []
    for (cond, match), g in cells.groupby(["condition", "matching"]):
        dirs = sorted(g["direction"].unique())
        per_dir = np.column_stack([_direction_scores(g[g["direction"] == d], spk_index, Wall)
                                   for d in dirs])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            final = np.nanmean(per_dir, axis=1)
        boot = final[1:][np.isfinite(final[1:])]
        lo, hi = (np.quantile(boot, [(1 - ci) / 2, 1 - (1 - ci) / 2]) if len(boot) > 1
                  else (np.nan, np.nan))
        sp = spk[(spk["condition"] == cond) & (spk["matching"] == match)]
        n_dir = sp.groupby("direction")["speaker"].nunique().reindex(dirs, fill_value=0)
        out.append(dict(condition=cond, matching=match, abx=float(final[0]), ci_lo=lo, ci_hi=hi,
                        n_speakers=int(sp["speaker"].nunique()),
                        n_speakers_min_dir=int(n_dir.min()), directions=",".join(dirs)))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- graded measure
def distance_gap(D, labels, speakers, vowels, cat1, cat2):
    """Mean within-category vs between-category DTW distance, and their gap in units of the
    spread of within-category distances ((between - within) / sd_within). 0 = no separation.
    within_mean = mean of the two categories' within means (unweighted)."""
    dev = D.device
    labels, speakers, vowels = map(np.asarray, (labels, speakers, vowels))
    keep = np.isin(labels, [cat1, cat2])
    ix = torch.from_numpy(np.where(keep)[0]).to(dev)
    Dk = D[ix][:, ix]
    lab = torch.from_numpy(np.where(labels[keep] == cat1, 1, 2)).to(dev)
    spk = torch.from_numpy(pd.factorize(speakers[keep])[0]).to(dev)
    vow = torch.from_numpy(pd.factorize(vowels[keep])[0]).to(dev)
    n = len(ix)
    offdiag = ~torch.eye(n, dtype=torch.bool, device=dev)
    same_spk = spk.view(-1, 1) == spk.view(1, -1)
    same_v = vow.view(-1, 1) == vow.view(1, -1)
    rows = []
    for cond, cmask in (("within", same_spk), ("across", ~same_spk)):
        for match, vmask in (("all", torch.ones_like(same_v)), ("same_vowel", same_v)):
            m = cmask & vmask & offdiag
            res = dict(condition=cond, matching=match)
            vals, sds = [], []
            for c in (1, 2):
                mc = m & (lab.view(-1, 1) == c) & (lab.view(1, -1) == c)
                x = Dk[mc]
                res[f"within_{c}_n_pairs"] = int(x.numel())
                vals.append(float(x.mean()) if x.numel() else np.nan)
                sds.append(float(x.var()) if x.numel() > 1 else np.nan)
            mb = m & (lab.view(-1, 1) == 1) & (lab.view(1, -1) == 2)
            xb = Dk[mb]
            res["within_mean"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
            res["between_mean"] = float(xb.mean()) if xb.numel() else np.nan
            sd_w = math.sqrt(np.nanmean(sds)) if np.isfinite(sds).any() else np.nan
            res["within_sd"] = sd_w
            res["gap_sd"] = (res["between_mean"] - res["within_mean"]) / sd_w if sd_w else np.nan
            res["between_n_pairs"] = int(xb.numel())
            rows.append(res)
    return pd.DataFrame(rows)
