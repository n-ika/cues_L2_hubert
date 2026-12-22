# Running on a SLURM cluster

1. Edit `slurm/config.sh`: data paths, how to activate your Python env, partition/account.
2. On a login node (needs internet), download both HuBERT models once:

       bash slurm/prefetch_models.sh

3. Submit (one GPU job per experiment; each runs pipeline -> sanity check -> plots):

   | experiment    | model + classifiers | stimuli                  | output folder          |
   |---------------|---------------------|--------------------------|------------------------|
   | `korean`      | Korean              | Korean /pu/ (L1)         | `results_korean/`      |
   | `korean_l2`   | Korean (same ones)  | English /pa/, b-p (L2)   | `results_korean_l2/`   |
                   (analysed as the English /b/-/p/ contrast: voiced = lenis, voiceless = aspirated)
   | `korean_both` | L1 then L2 in one job, trains the classifiers once | both |
   | `korean_l2_dose` | Korean model + a /b/-/p/ regression trained on N English tokens | English /pa/ | `results_korean_l2_dose/` |
   | `timit`       | English             | Beer/Pier                | `results_timit/`       |

       bash slurm/submit_all.sh                    # korean_both + timit
       bash slurm/submit_all.sh timit              # one experiment
       bash slurm/submit_all.sh korean_l2          # L2 only (needs results_korean/ from an earlier L1 run,
                                                   #  otherwise it trains the classifiers itself)

   or directly, from the project folder: `sbatch slurm/run_pipeline.sbatch korean_l2`
   (this uses the #SBATCH defaults in the script, not config.sh's resources).

`korean_l2_dose` (L2 experience sweep): TIMIT /b/ /p/ tokens are encoded with the Korean
HuBERT, and a regression per layer is trained on 0, 25, 100, 400 or all of them (`L2_DOSES`
in config.sh), several random draws per dose. 0 = the Korean categories mapped to /b/ and /p/.
Two families: English tokens only, and English tokens added to the mapped Korean tokens. Plots
are labelled by tokens learned and gated by held-out English accuracy; see `plot_dose.py`.

L2 only encodes the English stimuli and reuses `results_korean/layer_classifiers.joblib`;
its layer-accuracy gate is `results_korean/sanity` (same classifier). Re-plot any time,
CPU only: `sbatch slurm/plot.sbatch korean_l2`.

Outputs: `results_<experiment>/` (CSVs, classifiers, logs, PNG/PDF plots; L2 also
`decision_maps_all_closures.png` and `decision_maps_closure<N>.png`), job logs in `logs/`.

Human listeners (`HUMAN_PERCEPTION_FILE`): `pu_*` trials (Korean /pu/, three-way) go on the L1
plots, `pa_*` trials (English /pa/, b/p) on the L2 and TIMIT plots.
Corpus encodings are cached in `cache/`, so a rerun skips re-encoding.
