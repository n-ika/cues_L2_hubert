#!/bin/bash
# All plots for ONE experiment, from files that already exist in results_<experiment>/.
# No GPU needed. Called by plot.sbatch and by run_pipeline.sbatch; also fine on a login node:
#     bash slurm/plot_all.sh korean        # L1  (Korean model, Korean stimuli)
#     bash slurm/plot_all.sh korean_l2_dose   # L2 experience sweep (dose = English tokens learned)
#     bash slurm/plot_all.sh timit
# Writes into results_<experiment>/ :
#     cue_weights_by_layer{,_abs,_rel}{,_human}.png/.pdf
#     human_similarity_by_layer.csv/.png/.pdf   (korean, korean_l2_dose; needs HUMAN_PERCEPTION_FILE)
# Human data: the perception file has two tasks. pu_* (Korean /pu/, three-way) is drawn on the
# Korean L1 plots; pa_* (English /pa/, b/p) on the L2 dose and TIMIT plots. They are told apart by pair
# name (for_pla/for_asp/pla_asp vs voicing), so each plot only gets the matching listeners.
set -euo pipefail

EXP="${1:?usage: bash slurm/plot_all.sh <korean|korean_l2_dose|timit>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/config.sh"
declare -F activate_env >/dev/null && [[ -z "${CONDA_DEFAULT_ENV:-}" || "${CONDA_DEFAULT_ENV}" == base ]] && activate_env
cd "$PROJECT_DIR"
OUT="results_${EXP}"
CSV="$OUT/cue_weights_by_layer.csv"
if [[ "$EXP" == "korean_l2_dose" ]]; then
    [[ -f "$OUT/cue_weights_by_dose.csv" ]] || { echo "missing $OUT/cue_weights_by_dose.csv: run the sweep first" >&2; exit 1; }
    HUMAN_ARG=()
    if [[ -n "${HUMAN_PERCEPTION_FILE:-}" ]]; then
        mkdir -p results_human
        python human_weights.py "$HUMAN_PERCEPTION_FILE" -o results_human/human_weights_by_subject.csv \
            > results_human/human_weights.log
        HUMAN_ARG=(--human results_human/human_weights_by_subject.csv)
    fi
    for VIEW in "" "--absolute" "--relative"; do
        python plot_dose.py "$OUT" "${HUMAN_ARG[@]}" $VIEW
    done
    if [[ -n "${HUMAN_PERCEPTION_FILE:-}" ]]; then
        python human_similarity.py "$EXP" --perception "$HUMAN_PERCEPTION_FILE" | tee "$OUT/human_similarity.log"
        python plot_human_similarity.py "$OUT"
    fi
    echo "plots in $PROJECT_DIR/$OUT"
    exit 0
fi
[[ -f "$CSV" ]] || { echo "missing $CSV: run the pipeline first (sbatch slurm/run_pipeline.sbatch $EXP)" >&2; exit 1; }

# --- layer accuracy gate (written by sanity_check.py) ------------------------
ACC_DIR=""
compgen -G "$OUT/sanity/*/heldout_by_layer.csv" >/dev/null && ACC_DIR="$OUT/sanity"
ACC_ARG=()
if [[ -n "$ACC_DIR" ]]; then
    ACC_ARG=(--layer-accuracy "$ACC_DIR")
    echo "layer accuracy from $ACC_DIR"
else
    echo "WARNING: no heldout_by_layer.csv found: plots will NOT mark uninterpretable layers." >&2
    echo "         (run sanity_check.py, or re-run the full pipeline job)" >&2
fi

# --- human listeners (optional) ----------------------------------------------
HUMAN_ARG=()
if [[ -n "${HUMAN_PERCEPTION_FILE:-}" ]]; then
    [[ -f "$HUMAN_PERCEPTION_FILE" ]] || { echo "missing HUMAN_PERCEPTION_FILE: $HUMAN_PERCEPTION_FILE" >&2; exit 1; }
    mkdir -p results_human
    python human_weights.py "$HUMAN_PERCEPTION_FILE" -o results_human/human_weights_by_subject.csv \
        | tee results_human/human_weights.log
    HUMAN_ARG=(--human results_human/human_weights_by_subject.csv)
else
    echo "HUMAN_PERCEPTION_FILE is empty in slurm/config.sh: plotting layers only."
fi

TITLE_ARG=()
[[ "$EXP" == "korean" ]] && TITLE_ARG=(--title "L1: Korean HuBERT on Korean /pu/; humans: Korean listeners on /pu/")

# model only, then (if available) with the human band; signed, |beta|, relative share
for VIEW in "" "--absolute" "--relative"; do
    python plot_cue_weights.py "$CSV" "${ACC_ARG[@]}" "${TITLE_ARG[@]}" $VIEW
    if [[ ${#HUMAN_ARG[@]} -gt 0 ]]; then
        python plot_cue_weights.py "$CSV" "${ACC_ARG[@]}" "${HUMAN_ARG[@]}" "${TITLE_ARG[@]}" $VIEW
    fi
done

# how much each layer responds like the listeners (L1 only; the dose does this above)
if [[ "$EXP" == "korean" && ${#HUMAN_ARG[@]} -gt 0 ]]; then
    python human_similarity.py korean --perception "$HUMAN_PERCEPTION_FILE" | tee "$OUT/human_similarity.log"
    python plot_human_similarity.py "$OUT"
fi
echo "plots in $PROJECT_DIR/$OUT"
