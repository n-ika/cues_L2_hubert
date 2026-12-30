# shellcheck shell=bash disable=SC2034
# ---------------------------------------------------------------------------
# Cluster + data settings for the SLURM scripts. EDIT THIS FILE ONLY.
# Sourced by prefetch_models.sh, run_pipeline.sbatch and submit_all.sh.
# ---------------------------------------------------------------------------

# Project folder (the one containing run_pipeline.py). Default: parent of slurm/.
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# How to get a Python environment with requirements.txt installed.
# Pick ONE style and edit; this runs inside every job.
activate_env() {
    module purge
    module load cuda/13.0
    module load miniconda3/20240410
    source $(conda info --base)/etc/profile.d/conda.sh  # ensure conda commands work
    conda activate hubert
}

# Hugging Face cache, on a filesystem that compute nodes can read.
export HF_HOME="${HF_HOME:-$PROJECT_DIR/hf_cache}"

# Human perception data (tab-separated: sub file vot f0 closure choice). Used by the plots to
# draw the human listeners next to the layers. "" = plot layers only.
HUMAN_PERCEPTION_FILE="/projects/jurovlab/korean/schertz_15_jphon_stim_and_data/perception_data.txt"

# --- per-preset data paths -------------------------------------------------
KOREAN_CORPUS_ROOT="/projects/jurovlab/corpora/seoul-corpus/"       # Seoul corpus folder: phonemes.csv, sound-flac/, label-TextGrid/
KOREAN_STIMULI_CSV="/projects/jurovlab/korean/stim_kor/metadata.csv"  # CSV with relative paths to WAVs
KOREAN_WAV_DIR="/projects/jurovlab/korean/stim_kor/"     # "" if CSV has absolute paths

# L2 stimuli: the ENGLISH /pa/ continuum (b/p), judged by the L2 dose experiment's classifiers.
# stim_eng/metadata.csv has the same columns as the Korean one; its wav column is relative.
ENG_STIMULI_CSV="/projects/jurovlab/korean/stim_eng/metadata.csv"
ENG_WAV_DIR="/projects/jurovlab/korean/stim_eng/"

# L2 English corpus: Buckeye (speaker folders s01..s40, each with <recording>.wav/.phones/.words).
# Used by the L2 dose experiment and the L2 ABX, encoded with the Korean model.
BUCKEYE_CORPUS_ROOT="/projects/jurovlab/corpora/buckeye/raw/"

TIMIT_CORPUS_ROOT="/projects/jurovlab/corpora/timit/TIMIT/"                # has TRAIN/ and TEST/
TIMIT_STIMULI_CSV="/projects/jurovlab/korean/beer_pier_stimuli/metadata.csv"
TIMIT_WAV_DIR="/projects/jurovlab/korean/beer_pier_stimuli"

# Use a different HuBERT checkpoint (HF name or local folder) for both
# pipeline and sanity check. "" = the preset's default model.
MODEL_OVERRIDE=""

# L2 (Korean model on English /pa/): which Korean categories count as English /b/ and /p/.
# Comma separated; "" = default (voiced = lenis, voiceless = aspirated, fortis left out).
# e.g. L2_VOICELESS="fortis,aspirated"
L2_VOICED=""
L2_VOICELESS=""

# L2 experience sweep (experiment korean_l2_dose): the Korean model with a /b/-/p/ regression
# trained on N English (Buckeye) tokens. DOSES = N values, "all" = every Buckeye TRAIN token;
# 0 = Korean categories only. Each dose below "all" is drawn L2_DRAWS times (random tokens,
# speakers mixed). L2_C = the same regularisation for every condition.
L2_DOSES="0,25,100,400,1600,all"
L2_DRAWS=10
L2_C=0.01

# Extra flags for run_pipeline.py, e.g. "--unweighted"
EXTRA_PIPELINE_ARGS=""

# --- SLURM resources (used by submit_all.sh; override the #SBATCH defaults) -
JOB_PARTITION="jurov"        # e.g. gpu ; "" = cluster default
JOB_ACCOUNT="jurovlab"          # e.g. my_lab ; "" = none
JOB_TIME="08:00:00"
JOB_GPUS="1"            # 0 runs on CPU (slow but works)
JOB_CPUS="4"
JOB_MEM="32G"

