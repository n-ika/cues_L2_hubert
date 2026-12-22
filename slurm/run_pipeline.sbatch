#!/bin/bash
# Full pipeline for ONE experiment: train classifiers + stimulus cue weights,
# sanity checks, plots.
#
#   sbatch slurm/run_pipeline.sbatch korean        # L1: Korean model, Korean stimuli (/pu/)
#   sbatch slurm/run_pipeline.sbatch korean_l2     # L2: Korean model, English stimuli (/pa/): is it /b/ or /p/?
#   sbatch slurm/run_pipeline.sbatch korean_both   # L1 then L2 in one job (trains once)
#   sbatch slurm/run_pipeline.sbatch korean_l2_dose  # L2 sweep: Korean model + /b/-/p/ regression trained
#                                                  # on 0 ... all English (TIMIT) tokens
#   sbatch slurm/run_pipeline.sbatch timit         # English model, Beer/Pier (unchanged)
# (or use slurm/submit_all.sh to submit several with the resources in config.sh)
#
# L2 changes nothing about the model: it reuses the Korean-corpus classifiers that the L1
# run saved in results_korean/ and only encodes the English stimuli. The analysis is the
# English contrast: the Korean categories are mapped to voiced = lenis, voiceless = aspirated
# (fortis left out) and one /b/-/p/ pair is fitted (change: L2_VOICED / L2_VOICELESS in config.sh). If those do not exist
# yet, korean_l2 trains them itself (needs the Korean corpus).
#
#SBATCH --job-name=hubert-cues
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

#SBATCH --partition=jurov
#SBATCH --account=jurovlab

set -euo pipefail

EXPERIMENT="${1:?usage: sbatch slurm/run_pipeline.sbatch <korean|korean_l2|korean_both|timit>}"

# SLURM copies the script elsewhere, so locate config.sh via the submit dir.
CONFIG="${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/config.sh"
[[ -f "$CONFIG" ]] || CONFIG="$(dirname "$0")/config.sh"
[[ -f "$CONFIG" ]] || { echo "config.sh not found; submit from the project folder" >&2; exit 1; }
# shellcheck source=config.sh
source "$CONFIG"

case "$EXPERIMENT" in
    korean)      PRESET=korean; STEPS=(korean) ;;
    korean_l2)   PRESET=korean; STEPS=(korean_l2) ;;
    korean_both) PRESET=korean; STEPS=(korean korean_l2) ;;
    korean_l2_dose) PRESET=korean; STEPS=(korean_l2_dose) ;;
    timit)       PRESET=timit;  STEPS=(timit) ;;
    *) echo "unknown experiment '$EXPERIMENT' (korean|korean_l2|korean_both|korean_l2_dose|timit)" >&2; exit 1 ;;
esac

activate_env
cd "$PROJECT_DIR"
export PIPELINE_PRESET="$PRESET"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # models come from prefetch_models.sh
export PYTHONUNBUFFERED=1
mkdir -p logs

MODEL_ARG=()
[[ -n "$MODEL_OVERRIDE" ]] && MODEL_ARG=(--model "$MODEL_OVERRIDE")

echo "== $(date)  experiment=$EXPERIMENT  preset=$PRESET  node=$(hostname)  job=${SLURM_JOB_ID:-local}"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

run_one() {
    local EXP="$1" CORPUS STIM WAVS REUSE="" CONTRAST_ARG=()
    case "$EXP" in
        korean)    CORPUS="$KOREAN_CORPUS_ROOT"; STIM="$KOREAN_STIMULI_CSV"; WAVS="$KOREAN_WAV_DIR" ;;
        korean_l2) CORPUS="$KOREAN_CORPUS_ROOT"; STIM="$ENG_STIMULI_CSV";    WAVS="$ENG_WAV_DIR"
                   CONTRAST_ARG=(--contrast english)
                   [[ -n "$L2_VOICED" ]] && CONTRAST_ARG+=(--voiced "$L2_VOICED")
                   [[ -n "$L2_VOICELESS" ]] && CONTRAST_ARG+=(--voiceless "$L2_VOICELESS")
                   [[ -f results_korean/layer_classifiers.joblib ]] && REUSE="results_korean/layer_classifiers.joblib" ;;
        timit)     CORPUS="$TIMIT_CORPUS_ROOT";  STIM="$TIMIT_STIMULI_CSV";  WAVS="$TIMIT_WAV_DIR" ;;
    esac
    local OUT="results_${EXP}"
    mkdir -p "$OUT"

    # --- inputs ---------------------------------------------------------------
    local REQUIRED=("$STIM")
    if [[ -z "$REUSE" ]]; then          # the corpus is only needed to train the classifiers
        if [[ "$PRESET" == "korean" ]]; then
            REQUIRED+=("$CORPUS/phonemes.csv" "$CORPUS/label-TextGrid")      # Seoul: no TRAIN/TEST
        else
            REQUIRED+=("$CORPUS/TRAIN" "$CORPUS/TEST")
        fi
    fi
    for p in "${REQUIRED[@]}"; do
        [[ -e "$p" ]] || { echo "missing: $p  (edit slurm/config.sh)" >&2; exit 1; }
    done
    local WAV_ARG=() CORPUS_ARG=() REUSE_ARG=()
    [[ -n "$WAVS" ]] && WAV_ARG=(--wav-dir "$WAVS")
    if [[ -n "$REUSE" ]]; then REUSE_ARG=(--reuse-classifiers "$REUSE"); else CORPUS_ARG=(--corpus-root "$CORPUS"); fi

    echo "== [$EXP 1/3] pipeline: ${REUSE:+reuse classifiers from $REUSE; }encode stimuli, cue weights"
    # shellcheck disable=SC2086
    python run_pipeline.py --preset "$PRESET" "${CORPUS_ARG[@]}" "${REUSE_ARG[@]}" \
        --stimuli-csv "$STIM" "${WAV_ARG[@]}" "${MODEL_ARG[@]}" "${CONTRAST_ARG[@]}" --out-dir "$OUT" $EXTRA_PIPELINE_ARGS \
        | tee "$OUT/pipeline.log"

    if [[ -z "$REUSE" ]]; then
        echo "== [$EXP 2/3] sanity checks: held-out accuracy + context leakage"
        python sanity_check.py --preset "$PRESET" --corpus-root "$CORPUS" \
            --models "$OUT/layer_classifiers.joblib" --out "$OUT/sanity" "${MODEL_ARG[@]}" \
            | tee "$OUT/sanity_check.log"
    else
        echo "== [$EXP 2/3] sanity checks: skipped (same classifiers as results_korean/, see results_korean/sanity)"
    fi

    echo "== [$EXP 3/3] plots"
    bash "$PROJECT_DIR/slurm/plot_all.sh" "$EXP"
}

run_dose() {
    local OUT="results_korean_l2_dose" WAV_ARG=()
    mkdir -p "$OUT"
    for p in "$TIMIT_CORPUS_ROOT/TRAIN" "$TIMIT_CORPUS_ROOT/TEST" "$ENG_STIMULI_CSV" \
             "$KOREAN_CORPUS_ROOT/phonemes.csv" "$KOREAN_CORPUS_ROOT/label-TextGrid"; do
        [[ -e "$p" ]] || { echo "missing: $p  (edit slurm/config.sh)" >&2; exit 1; }
    done
    [[ -n "$ENG_WAV_DIR" ]] && WAV_ARG=(--wav-dir "$ENG_WAV_DIR")

    echo "== [dose 1/3] encode TIMIT /b/ /p/ tokens with the Korean model (TIMIT token definition)"
    PIPELINE_PRESET=timit python encode_english_tokens.py --timit-root "$TIMIT_CORPUS_ROOT" \
        "${MODEL_ARG[@]}" --out "$OUT/english_tokens_koreanhubert.joblib" | tee "$OUT/encode_english.log"

    echo "== [dose 2/3] sweep: doses=$L2_DOSES draws=$L2_DRAWS C=$L2_C"
    local VOICE_ARG=()
    [[ -n "$L2_VOICED" ]] && VOICE_ARG+=(--voiced "$L2_VOICED")
    [[ -n "$L2_VOICELESS" ]] && VOICE_ARG+=(--voiceless "$L2_VOICELESS")
    PIPELINE_PRESET=korean python run_l2_dose.py --preset korean --corpus-root "$KOREAN_CORPUS_ROOT" \
        --stimuli-csv "$ENG_STIMULI_CSV" "${WAV_ARG[@]}" "${MODEL_ARG[@]}" "${VOICE_ARG[@]}" \
        --english-tokens "$OUT/english_tokens_koreanhubert.joblib" --out-dir "$OUT" \
        --doses "$L2_DOSES" --draws "$L2_DRAWS" --C "$L2_C" --n-jobs "${SLURM_CPUS_PER_TASK:-4}" \
        | tee "$OUT/dose.log"

    echo "== [dose 3/3] plots"
    bash "$PROJECT_DIR/slurm/plot_all.sh" korean_l2_dose
}

for S in "${STEPS[@]}"; do
    if [[ "$S" == "korean_l2_dose" ]]; then run_dose; else run_one "$S"; fi
done
echo "== done $(date). Results in $PROJECT_DIR/results_*"
