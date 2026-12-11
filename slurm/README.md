# Running on a SLURM cluster

1. Edit `slurm/config.sh`: data paths, how to activate your Python env, partition/account.
2. On a login node (needs internet), download both HuBERT models once:

       bash slurm/prefetch_models.sh

3. Submit (one GPU job per preset; each runs pipeline -> sanity check -> plots):

       bash slurm/submit_all.sh            # korean + timit
       bash slurm/submit_all.sh timit      # one preset

   or directly, from the project folder: `sbatch slurm/run_pipeline.sbatch timit`
   (this uses the #SBATCH defaults in the script, not config.sh's resources).

Outputs: `results_<preset>/` (CSVs, classifiers, logs, PNG/PDF plots), job logs in `logs/`.
Corpus encodings are cached in `cache/`, so a rerun skips re-encoding.
