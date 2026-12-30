#!/bin/bash
# Redo only the ABX summary table (scores + bootstrap bands) and the plots from a finished run's
# abx_cells.csv.gz. No encoding, no GPU; a few seconds to a minute per experiment.
#
#   sbatch slurm/abx_resummarise.sbatch                       # korean and buckeye_korean_model
#   sbatch slurm/abx_resummarise.sbatch korean                # one experiment
#
#SBATCH --job-name=hubert-abx-summary
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

#SBATCH --partition=jurov
#SBATCH --account=jurovlab

set -euo pipefail
EXPERIMENTS=("$@")
[[ ${#EXPERIMENTS[@]} -eq 0 ]] && EXPERIMENTS=(korean buckeye_korean_model)

CONFIG="${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/config.sh"
[[ -f "$CONFIG" ]] || CONFIG="$(dirname "$0")/config.sh"
[[ -f "$CONFIG" ]] || { echo "config.sh not found; submit from the project folder" >&2; exit 1; }
# shellcheck source=config.sh
source "$CONFIG"

activate_env
cd "$PROJECT_DIR"
export PYTHONUNBUFFERED=1
mkdir -p logs
echo "== $(date)  experiments=${EXPERIMENTS[*]}  node=$(hostname)  job=${SLURM_JOB_ID:-local}  commit=$(git rev-parse --short HEAD)"

for EXP in "${EXPERIMENTS[@]}"; do
    case "$EXP" in
        korean)             OUT="results_korean/abx";             TITLE="L1: Korean model, Seoul corpus" ;;
        buckeye_korean_model) OUT="results_buckeye_korean_model/abx"; TITLE="L2: Korean model, Buckeye /b/-/p/" ;;
        *) echo "unknown experiment '$EXP' (korean|buckeye_korean_model)" >&2; exit 1 ;;
    esac
    [[ -f "$OUT/abx_cells.csv.gz" ]] || { echo "missing $OUT/abx_cells.csv.gz: run slurm/abx.sbatch $EXP first" >&2; exit 1; }
    echo "== $EXP"
    python run_abx.py --from-cells "$OUT"
    python plot_abx.py "$OUT" --title "$TITLE"
done
echo "== done $(date)"
