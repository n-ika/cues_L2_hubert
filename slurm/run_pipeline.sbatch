#!/bin/bash
# Full pipeline for ONE preset: train classifiers + stimulus cue weights,
# then sanity checks, then plots.
#
#   sbatch slurm/run_pipeline.sbatch korean
#   sbatch slurm/run_pipeline.sbatch timit
# (or use slurm/submit_all.sh to submit both with the resources in config.sh)
#
#SBATCH --job-name=hubert-cues
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

set -euo pipefail

PRESET="${1:?usage: sbatch slurm/run_pipeline.sbatch <korean|timit>}"

# SLURM copies the script elsewhere, so locate config.sh via the submit dir.
CONFIG="${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/config.sh"
[[ -f "$CONFIG" ]] || CONFIG="$(dirname "$0")/config.sh"
[[ -f "$CONFIG" ]] || { echo "config.sh not found; submit from the project folder" >&2; exit 1; }
# shellcheck source=config.sh
source "$CONFIG"

case "$PRESET" in
    korean) CORPUS="$KOREAN_CORPUS_ROOT"; STIM="$KOREAN_STIMULI_CSV"; WAVS="$KOREAN_WAV_DIR" ;;
    timit)  CORPUS="$TIMIT_CORPUS_ROOT";  STIM="$TIMIT_STIMULI_CSV";  WAVS="$TIMIT_WAV_DIR" ;;
    *) echo "unknown preset '$PRESET' (korean|timit)" >&2; exit 1 ;;
esac
if [[ "$PRESET" == "korean" ]]; then
    REQUIRED=("$CORPUS/phonemes.csv" "$CORPUS/label-TextGrid" "$STIM")   # Seoul: no TRAIN/TEST
else
    REQUIRED=("$CORPUS/TRAIN" "$CORPUS/TEST" "$STIM")
fi
for p in "${REQUIRED[@]}"; do
    [[ -e "$p" ]] || { echo "missing: $p  (edit slurm/config.sh)" >&2; exit 1; }
done

activate_env
cd "$PROJECT_DIR"
export PIPELINE_PRESET="$PRESET"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # models come from prefetch_models.sh
export PYTHONUNBUFFERED=1
OUT="results_${PRESET}"
mkdir -p "$OUT" logs

WAV_ARG=()
[[ -n "$WAVS" ]] && WAV_ARG=(--wav-dir "$WAVS")
MODEL_ARG=()
[[ -n "$MODEL_OVERRIDE" ]] && MODEL_ARG=(--model "$MODEL_OVERRIDE")

echo "== $(date)  preset=$PRESET  node=$(hostname)  job=${SLURM_JOB_ID:-local}"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "== [1/3] pipeline: encode corpus, train per-layer classifiers, stimuli, cue weights"
# shellcheck disable=SC2086
python run_pipeline.py --preset "$PRESET" --corpus-root "$CORPUS" \
    --stimuli-csv "$STIM" "${WAV_ARG[@]}" "${MODEL_ARG[@]}" --out-dir "$OUT" $EXTRA_PIPELINE_ARGS \
    | tee "$OUT/pipeline.log"

echo "== [2/3] sanity checks: held-out accuracy + context leakage"
python sanity_check.py --preset "$PRESET" --corpus-root "$CORPUS" \
    --models "$OUT/layer_classifiers.joblib" --out "$OUT/sanity" "${MODEL_ARG[@]}" \
    | tee "$OUT/sanity_check.log"

echo "== [3/3] plots"
# layers whose held-out accuracy (from step 2) is too low are hatched, not drawn
python plot_cue_weights.py "$OUT/cue_weights_by_layer.csv" --layer-accuracy "$OUT/sanity"
python plot_cue_weights.py "$OUT/cue_weights_by_layer.csv" --layer-accuracy "$OUT/sanity" --absolute

echo "== done $(date). Results in $PROJECT_DIR/$OUT"
