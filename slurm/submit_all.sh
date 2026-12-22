#!/bin/bash
# Submit the pipeline for one or more experiments with the resources in config.sh.
#     bash slurm/submit_all.sh                     # korean_both (L1 then L2) and timit
#     bash slurm/submit_all.sh timit               # just one
#     bash slurm/submit_all.sh korean korean_l2    # L1 and L2 as separate jobs (see note)
# Experiments: korean (L1) | korean_l2 (L2) | korean_both (L1 then L2, trains once) | timit
# Note: submitted as two parallel jobs, korean_l2 cannot reuse the classifiers that korean
# is still training and would train its own. Use korean_both, or submit korean_l2 after
# korean has finished.
# Run from anywhere; jobs are submitted from the project folder.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$PROJECT_DIR"
mkdir -p logs

PRESETS=("$@")
[[ ${#PRESETS[@]} -eq 0 ]] && PRESETS=(korean_both timit)

if [[ ! -d "$HF_HOME/hub" ]]; then
    echo "No models in $HF_HOME. Run: bash slurm/prefetch_models.sh" >&2
    exit 1
fi

ARGS=(--time="$JOB_TIME" --cpus-per-task="$JOB_CPUS" --mem="$JOB_MEM")
[[ -n "$JOB_PARTITION" ]] && ARGS+=(--partition="$JOB_PARTITION")
[[ -n "$JOB_ACCOUNT" ]] && ARGS+=(--account="$JOB_ACCOUNT")
if [[ "$JOB_GPUS" == "0" ]]; then ARGS+=(--gres=none); else ARGS+=(--gres="gpu:$JOB_GPUS"); fi

for p in "${PRESETS[@]}"; do
    sbatch "${ARGS[@]}" --job-name="hubert-cues-$p" slurm/run_pipeline.sbatch "$p"
done
echo "Logs: $PROJECT_DIR/logs/   Results: $PROJECT_DIR/results_<experiment>/"
