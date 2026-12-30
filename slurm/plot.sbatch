#!/bin/bash
# Re-make the plots for ONE experiment from existing results (CPU only, a minute or two):
#     sbatch slurm/plot.sbatch korean
#     sbatch slurm/plot.sbatch korean_l2_dose
#     sbatch slurm/plot.sbatch timit
#
#SBATCH --job-name=hubert-plots
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

#SBATCH --partition=jurov
#SBATCH --account=jurovlab

set -euo pipefail
EXPERIMENT="${1:?usage: sbatch slurm/plot.sbatch <korean|korean_l2_dose|timit>}"

# SLURM copies this script elsewhere: find the project via the submit dir.
CONFIG="${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/config.sh"
[[ -f "$CONFIG" ]] || CONFIG="$(dirname "$0")/config.sh"
[[ -f "$CONFIG" ]] || { echo "config.sh not found; submit from the project folder" >&2; exit 1; }
source "$CONFIG"

activate_env
cd "$PROJECT_DIR"
mkdir -p logs
export PYTHONUNBUFFERED=1
bash slurm/plot_all.sh "$EXPERIMENT"
