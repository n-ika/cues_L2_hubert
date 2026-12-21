#!/bin/bash
# All plots for ONE preset, from files that already exist in results_<preset>/.
# No GPU needed. Called by plot.sbatch and by run_pipeline.sbatch; also fine on a login node:
#     bash slurm/plot_all.sh korean
#     bash slurm/plot_all.sh timit
# Writes into results_<preset>/ :
#     cue_weights_by_layer{,_abs,_rel}{,_human}.png/.pdf
set -euo pipefail

PRESET="${1:?usage: bash slurm/plot_all.sh <korean|timit>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/config.sh"
declare -F activate_env >/dev/null && [[ -z "${CONDA_DEFAULT_ENV:-}" || "${CONDA_DEFAULT_ENV}" == base ]] && activate_env
cd "$PROJECT_DIR"
OUT="results_${PRESET}"
CSV="$OUT/cue_weights_by_layer.csv"
[[ -f "$CSV" ]] || { echo "missing $CSV: run the pipeline first (sbatch slurm/run_pipeline.sbatch $PRESET)" >&2; exit 1; }

# --- layer accuracy gate (written by sanity_check.py) ------------------------
ACC_ARG=()
if compgen -G "$OUT/sanity/*/heldout_by_layer.csv" >/dev/null; then
    ACC_ARG=(--layer-accuracy "$OUT/sanity")
else
    echo "WARNING: no $OUT/sanity/*/heldout_by_layer.csv: plots will NOT mark uninterpretable layers." >&2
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

# model only, then (if available) with the human band; signed, |beta|, relative share
for VIEW in "" "--absolute" "--relative"; do
    python plot_cue_weights.py "$CSV" "${ACC_ARG[@]}" $VIEW
    if [[ ${#HUMAN_ARG[@]} -gt 0 ]]; then
        python plot_cue_weights.py "$CSV" "${ACC_ARG[@]}" "${HUMAN_ARG[@]}" $VIEW
    fi
done
echo "plots in $PROJECT_DIR/$OUT"
