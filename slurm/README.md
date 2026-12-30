# Running on a SLURM cluster

1. Edit `slurm/config.sh`: data paths, how to activate your Python env, partition/account.
2. On a login node (needs internet), download both HuBERT models once:

       bash slurm/prefetch_models.sh

3. Submit (one GPU job per experiment; each runs pipeline -> sanity check -> plots):

   | experiment       | model + classifiers | stimuli          | output folder             |
   |------------------|---------------------|------------------|---------------------------|
   | `korean`         | Korean              | Korean /pu/ (L1) | `results_korean/`         |
   | `korean_l2_dose` | Korean model + a /b/-/p/ regression trained on N English (Buckeye) tokens | English /pa/ (L2) | `results_korean_l2_dose/` |
   | `timit`          | English (not part of the Korean project; kept for later) | Beer/Pier | `results_timit/` |

       bash slurm/submit_all.sh                    # korean + korean_l2_dose
       bash slurm/submit_all.sh korean             # one experiment

   or directly, from the project folder: `sbatch slurm/run_pipeline.sbatch korean_l2_dose`
   (this uses the #SBATCH defaults in the script, not config.sh's resources).

`korean_l2_dose` (L2 experience sweep): Buckeye /b/ /p/ tokens (word-initial, before a vowel;
`BUCKEYE_CORPUS_ROOT` in config.sh) are encoded with the Korean HuBERT, and a regression per
layer is trained on 25, 100, 400, 1600 or all of them (`L2_DOSES` in config.sh), several random
draws per dose. 0 = the Korean-corpus classifier with the Korean categories mapped to /b/ and
/p/ (voiced = lenis, voiceless = aspirated; `L2_VOICED` / `L2_VOICELESS`). Training tokens come
from 32 Buckeye speakers; the other 8 (`TEST_SPEAKERS` in config.py's buckeye preset) are held
out and give the English accuracy that gates the plots; see `plot_dose.py`. Re-plot any time,
CPU only: `sbatch slurm/plot.sbatch korean_l2_dose`.

Outputs: `results_<experiment>/` (CSVs, classifiers, logs, PNG/PDF plots), job logs in `logs/`.

Human-likeness by layer (`human_similarity.py`, `plot_human_similarity.py`; run by the plot
step of `korean` and `korean_l2_dose` when `HUMAN_PERCEPTION_FILE` is set): per layer (and per
Korean pair / per dose), the correlation between the listeners' and the layer's response to
each of the 147 stimuli, and the cosine between the layer's and the listeners' cue-weight
vectors, with a listener-bootstrap band and a listener split-half ceiling. Output:
`results_<experiment>/human_similarity_by_layer.csv/.png`.

Category distance by layer: ABX on corpus tokens (no classifier):

       sbatch slurm/abx.sbatch korean                # L1: Korean model, Seoul tokens, 3 pairs
       sbatch slurm/abx.sbatch buckeye_korean_model  # L2: Korean model, Buckeye /b/ vs /p/, all 40 speakers

  Each token = its HuBERT frames over stop + 40 ms of vowel (the frames the cue-weight pipeline
  averages, kept as a sequence; one extra encoding pass, cached in `cache/frames_*`). Tokens are
  compared by DTW with angular frame distance. ABX: is X closer to A (same category) than to B?
  50% = chance. Within-speaker (A, B, X one speaker) and across-speaker (X another speaker), for
  any following vowel and for the same following vowel; 95% speaker-bootstrap bands. Output in
  `results_<experiment>/abx/`: `abx_by_layer.png`, `distance_gap_by_layer.png`,
  `distance_means_{all,same_vowel}.png`, and the CSVs behind them (`abx_by_layer.csv` has every
  number, `abx_cells.csv.gz` every cell). Redo the summary table and plots from the saved cells
  (no GPU): `sbatch slurm/abx_resummarise.sbatch [korean|buckeye_korean_model]`.

Human listeners (`HUMAN_PERCEPTION_FILE`): `pu_*` trials (Korean /pu/, three-way) go on the L1
plots, `pa_*` trials (English /pa/, b/p) on the L2 dose and TIMIT plots.
Corpus encodings are cached in `cache/`, so a rerun skips re-encoding.
