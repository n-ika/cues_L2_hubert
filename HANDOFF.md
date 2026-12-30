# Handoff (2026-12-30)

Moving the project from a claude.ai chat sandbox (no torch / no GPU, everything tested with
stubs, real HuBERT never run there) to Claude Code, so work can be tested on real encodings.

## State of the repo
- `master` is the clean base (last commit "L2;"). It contains the L1/L2/dose/TIMIT pipelines,
  heatmaps, dose plots, the balanced-accuracy gate and the human-listener plots.
- Branch `clean` is a backup snapshot of the AUC / boundary / cue-range experiment. **That
  work was dropped on purpose** (the user will not use it for now). Do not merge or revive it
  unless asked. It can be deleted later.
- Branch `j-edits` is an old unrelated branch; ignore.

## Next task: cosine distances + ABX, as ONE analysis
Goal: for each layer, how close/far apart are the two phonetic categories of a pair, using corpus
tokens (no classifier), shown by layer.
- Pairs: the three Korean pairs (for_len, for_asp, len_asp) with the Korean model on Seoul
  corpus tokens; and English /b/ vs /p/ from TIMIT tokens run through the **Korean** model
  (L2 voicing pair). (Optionally also TIMIT with the English model.)
- Distance: cosine distance between pooled token vectors (same pooling as the cue-weight
  pipeline), each dimension z-scored over the corpus tokens first.
- **ABX**: A and X from the same category, B from the other; hit if d(A,X) < d(B,X). Score =
  proportion of hits, averaged over both directions; chance 50%. The user wants **both
  within-speaker (A, B, X same speaker) and across-speaker (X from a different speaker than A and
  B)**, as is standard in the ABX literature. Handle categories with few tokens (Korean fortis
  is small) and report n.
- Vowel: the user chose BOTH versions: (1) stop + 40 ms of vowel (same unit as the cue weights),
  (2) stop only, as a control. For each, both all tokens and only tokens with the **same
  following vowel** (the vowel confound stays in the corpus; this is a comparison, not a filter).
  Stop-only needs one extra encoding pass (the cache stores pooled vectors only).
- Plot per layer: ABX score (line per pair, chance line at 0.5), plus a secondary plot of mean
  between-category vs within-category cosine.
- Also still to do: no uncertainty yet. Consider a speaker-level bootstrap for confidence bands.

### Prototype from the chat (not in the repo yet)
`category_distance_files.zip` has a tested prototype (stub data only): `category_distance.py`,
`run_category_distance.py`, `plot_category_distance.py`, `slurm/category_distance.sbatch`,
and small edits to `config.py` (env var `PIPELINE_VOWEL_WINDOW_MS`, `MIN_VOWEL_S`) and
`corpus.py` (vowel-duration check uses `MIN_VOWEL_S`). It computes mean between/within cosine
over token pairs, a same-vowel version, and a centroid cosine. Lessons from it:
- The cosine between the two category MEAN vectors is degenerate (about 0.997 for any pair on raw
  vectors; exactly -1 for two balanced classes after centering). Do not use it as the main measure.
- The prototype's "within minus between" is a graded version of ABX. ABX replaces it as the
  headline measure. Reuse the standardisation, grouping-by-vowel and plotting code.
- Verify against a brute-force loop on small data, then run for real.
Ask the user to upload that zip, or rewrite it from this description.

## Open items
- A comment on the methodology doc (Claude Docs, "Methodology: how cue weights are obtained for
  each HuBERT layer") asks whether to say closure is not separated in the Korean training tokens.
  Unanswered.
- Human `pa_*` choice coding (1 = /p/?) is assumed, not confirmed.
- First real HuBERT runs of the whole pipeline on the cluster should be eyeballed for sanity
  (token counts per class, layer accuracy, cue-weight signs).
