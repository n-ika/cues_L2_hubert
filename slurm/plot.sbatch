#!/bin/bash
# Re-make the plots for ONE preset from existing results (CPU only, a minute or two):
#     sbatch slurm/plot.sbatch korean
#     sbatch slurm/plot.sbatch timit
#
#SBATCH --job-name=hubert-plots
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

# --- SLURM resources (used by submit_all.sh; override the #SBATCH defaults) -
JOB_PARTITION="jurov"        # e.g. gpu ; "" = cluster default
JOB_ACCOUNT="jurovlab"          # e.g. my_lab ; "" = none
JOB_TIME="08:00:00"
JOB_GPUS="1"            # 0 runs on CPU (slow but works)
JOB_CPUS="4"
JOB_MEM="32G"

set -euo pipefail
PRESET="${1:?usage: sbatch slurm/plot.sbatch <korean|timit>}"

# SLURM copies this script elsewhere: find the project via the submit dir.
CONFIG="${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/config.sh"
[[ -f "$CONFIG" ]] || CONFIG="$(dirname "$0")/config.sh"
[[ -f "$CONFIG" ]] || { echo "config.sh not found; submit from the project folder" >&2; exit 1; }
source "$CONFIG"

activate_env
cd "$PROJECT_DIR"
mkdir -p logs
export PIPELINE_PRESET="$PRESET" PYTHONUNBUFFERED=1
bash slurm/plot_all.sh "$PRESET"
