#!/bin/bash
# How well does each HuBERT layer keep two categories apart? ABX on corpus tokens (no classifier).
# One GPU job per experiment: encode the corpus as frame sequences (cached), DTW + ABX per layer,
# then the plots.
#
#   sbatch slurm/abx.sbatch korean              # L1: Korean model, Seoul tokens, 3 pairs
#   sbatch slurm/abx.sbatch buckeye_korean_model  # L2: Korean model, Buckeye /b/ vs /p/ (all 40 speakers)
#
# Results: results_<experiment>/abx/ (CSVs + plots; see run_abx.py and plot_abx.py).
#
#SBATCH --job-name=hubert-abx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

#SBATCH --partition=jurov
#SBATCH --account=jurovlab

set -euo pipefail
EXPERIMENT="${1:?usage: sbatch slurm/abx.sbatch <korean|buckeye_korean_model> [extra run_abx.py args]}"
shift || true

CONFIG="${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/config.sh"
[[ -f "$CONFIG" ]] || CONFIG="$(dirname "$0")/config.sh"
[[ -f "$CONFIG" ]] || { echo "config.sh not found; submit from the project folder" >&2; exit 1; }
# shellcheck source=config.sh
source "$CONFIG"

KOREAN_MODEL="${KOREAN_MODEL:-team-lucid/hubert-base-korean}"
case "$EXPERIMENT" in
    korean)             PRESET=korean; CORPUS="$KOREAN_CORPUS_ROOT"; OUT="results_korean/abx"
                        TITLE="L1: Korean model, Seoul corpus" ;;
    buckeye_korean_model) PRESET=buckeye; CORPUS="$BUCKEYE_CORPUS_ROOT"; OUT="results_buckeye_korean_model/abx"
                        TITLE="L2: Korean model, Buckeye /b/-/p/" ;;
    *) echo "unknown experiment '$EXPERIMENT' (korean|buckeye_korean_model)" >&2; exit 1 ;;
esac

activate_env
cd "$PROJECT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p logs "$OUT"

if [[ "$PRESET" == "korean" ]]; then
    for p in "$CORPUS/phonemes.csv" "$CORPUS/label-TextGrid"; do
        [[ -e "$p" ]] || { echo "missing: $p  (edit slurm/config.sh)" >&2; exit 1; }
    done
else
    compgen -G "$CORPUS/*/*/*.phones" >/dev/null || { echo "no Buckeye .phones under $CORPUS  (edit slurm/config.sh)" >&2; exit 1; }
fi

echo "== $(date)  experiment=$EXPERIMENT  node=$(hostname)  job=${SLURM_JOB_ID:-local}"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

python run_abx.py --preset "$PRESET" --corpus-root "$CORPUS" --model "$KOREAN_MODEL" \
    --out-dir "$OUT" "$@" | tee "$OUT/run_abx.log"
python plot_abx.py "$OUT" --title "$TITLE"
echo "== done $(date). Results in $PROJECT_DIR/$OUT"
