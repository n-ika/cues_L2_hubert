#!/bin/bash
# All plots for ONE experiment, from files that already exist in results_<experiment>/.
# No GPU needed. Called by plot.sbatch and by run_pipeline.sbatch; also fine on a login node:
#     bash slurm/plot_all.sh korean        # L1  (Korean model, Korean stimuli)
#     bash slurm/plot_all.sh korean_l2     # L2  (Korean model, English stimuli, b/p contrast)
#     bash slurm/plot_all.sh korean_l2_dose   # L2 experience sweep (dose = English tokens learned)
#     bash slurm/plot_all.sh timit
# Writes into results_<experiment>/ :
#     cue_weights_by_layer{,_abs,_rel}{,_human}.png/.pdf
#     boundaries_by_layer{,_human}.png/.pdf, cue_range_by_layer{,_human}.png/.pdf, boundary_summary.csv
#     layer_quality.png/.pdf   (held-out AUC per pair + balanced accuracy; needs the sanity output)
#     decision_maps_all_closures.png/.pdf + decision_maps_closure<N>.png   (korean_l2 only)
# Human data: the perception file has two tasks. pu_* (Korean /pu/, three-way) is drawn on the
# Korean L1 plots; pa_* (English /pa/, b/p) on the L2 and TIMIT plots. They are told apart by pair
# name (for_len/for_asp/len_asp vs voicing), so each plot only gets the matching listeners.
set -euo pipefail

EXP="${1:?usage: bash slurm/plot_all.sh <korean|korean_l2|timit>}"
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
    echo "plots in $PROJECT_DIR/$OUT"
    exit 0
fi
[[ -f "$CSV" ]] || { echo "missing $CSV: run the pipeline first (sbatch slurm/run_pipeline.sbatch $EXP)" >&2; exit 1; }

# --- layer accuracy gate (written by sanity_check.py) ------------------------
# The accuracy belongs to the classifier. L2 uses the same classifier as L1,
# so it falls back to results_korean/sanity.
ACC_DIR=""
for d in "$OUT/sanity" "results_korean/sanity"; do
    if [[ "$EXP" == "korean_l2" || "$d" == "$OUT/sanity" ]] && compgen -G "$d/*/heldout_by_layer.csv" >/dev/null; then
        ACC_DIR="$d"; break
    fi
done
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
[[ "$EXP" == "korean_l2" ]] && TITLE_ARG=(--title "L2: Korean HuBERT judging English /pa/ (voiced = lenis, voiceless = aspirated); humans: Korean listeners on English /pa/")
[[ "$EXP" == "korean" ]] && TITLE_ARG=(--title "L1: Korean HuBERT on Korean /pu/; humans: Korean listeners on /pu/")

# model only, then (if available) with the human band; signed, |beta|, relative share
for VIEW in "" "--absolute" "--relative"; do
    python plot_cue_weights.py "$CSV" "${ACC_ARG[@]}" "${TITLE_ARG[@]}" $VIEW
    if [[ ${#HUMAN_ARG[@]} -gt 0 ]]; then
        python plot_cue_weights.py "$CSV" "${ACC_ARG[@]}" "${HUMAN_ARG[@]}" "${TITLE_ARG[@]}" $VIEW
    fi
done

# --- boundaries and cue range (ms / Hz instead of z-scored betas) ------------
python boundary.py "$OUT"
HB_ARG=()
[[ ${#HUMAN_ARG[@]} -gt 0 ]] && HB_ARG=(--human results_human/human_boundaries_by_subject.csv)
python plot_boundaries.py "$OUT/boundary_summary.csv" "${ACC_ARG[@]}" "${TITLE_ARG[@]}"
if [[ ${#HB_ARG[@]} -gt 0 ]]; then
    python plot_boundaries.py "$OUT/boundary_summary.csv" "${ACC_ARG[@]}" "${HB_ARG[@]}" "${TITLE_ARG[@]}"
fi

# --- held-out AUC per category pair + the accuracy gate, per layer -------------
if [[ -n "$ACC_DIR" ]]; then
    L2Q=()
    SKIP_LQ=0
    if [[ "$EXP" == "korean_l2" ]]; then
        if [[ "${L2_VOICED:-}${L2_VOICELESS:-}" == *,* ]]; then
            echo "NOTE: L2_VOICED/L2_VOICELESS combine several Korean classes: the pair AUCs cannot show that" \
                 "contrast, skipping layer_quality.png" >&2
            SKIP_LQ=1
        fi
        L2Q=(--l2 --voiced "${L2_VOICED:-lenis}" --voiceless "${L2_VOICELESS:-aspirated}")
    fi
    [[ $SKIP_LQ -eq 1 ]] || python plot_layer_quality.py "$ACC_DIR" -o "$OUT/layer_quality.png" "${L2Q[@]}"
fi

# decision maps: what each layer decides over the VOT x f0 grid (L2 only)
if [[ "$EXP" == "korean_l2" ]]; then
    python plot_heatmaps.py "$OUT/stimulus_decisions_by_layer.csv" "${ACC_ARG[@]}" --by-closure \
        --classes b,p --title "Korean HuBERT on English /pa/ stimuli (L2): voiced vs voiceless"
fi
echo "plots in $PROJECT_DIR/$OUT"
