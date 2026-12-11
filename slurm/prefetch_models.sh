#!/bin/bash
# Run ONCE on a login node (which has internet) before submitting jobs:
#     bash slurm/prefetch_models.sh
# Downloads both HuBERT checkpoints into $HF_HOME so jobs can run offline.
set -euo pipefail
source "$(dirname "$0")/config.sh"
activate_env
mkdir -p "$HF_HOME"
cd "$PROJECT_DIR"
python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ["team-lucid/hubert-base-korean", "facebook/hubert-base-ls960"]:
    path = snapshot_download(repo)
    print(f"downloaded {repo} -> {path}")
PY
echo "Models cached in $HF_HOME"
