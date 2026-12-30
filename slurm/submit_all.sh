#!/bin/bash
# Submit the pipeline for one or more experiments with the resources in config.sh.
#     bash slurm/submit_all.sh                     # korean (L1) and korean_l2_dose (L2)
#     bash slurm/submit_all.sh korean              # just one
# Experiments: korean (L1) | korean_l2_dose (L2 sweep) | timit (English model, not in this project)
# The ABX jobs are separate: sbatch slurm/abx.sbatch korean | buckeye_korean_model
# Run from anywhere; jobs are submitted from the project folder.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$PROJECT_DIR"
mkdir -p logs

PRESETS=("$@")
[[ ${#PRESETS[@]} -eq 0 ]] && PRESETS=(korean korean_l2_dose)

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
