#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# download_model.sh
# Downloads Qwen2.5-7B-Instruct GGUF (Q4_K_M) from Hugging Face
# Runs inside the model-downloader container (one-shot)
# ──────────────────────────────────────────────────────────────────────────────
set -euo pipefail

MODEL_REPO="${MODEL_REPO:-Qwen/Qwen2.5-7B-Instruct-GGUF}"
MODEL_FILE="${MODEL_FILE:-qwen2.5-7b-instruct-q4_k_m.gguf}"
DEST="/models/${MODEL_FILE}"

# Check if already downloaded
if [ -f "${DEST}" ]; then
    SIZE=$(du -sh "${DEST}" | cut -f1)
    echo "✅ Model already exists at ${DEST} (${SIZE}) — skipping download."
    exit 0
fi

echo "📦 Installing huggingface-hub …"
pip install -q huggingface-hub

echo "⬇️  Downloading ${MODEL_FILE} from ${MODEL_REPO} …"
echo "    This will download ~4.7 GB. Please be patient."

python3 - <<'PYEOF'
import os
from huggingface_hub import hf_hub_download

repo  = os.environ["MODEL_REPO"]
fname = os.environ["MODEL_FILE"]
dest  = f"/models/{fname}"

print(f"Repo  : {repo}")
print(f"File  : {fname}")
print(f"Saving: {dest}")

path = hf_hub_download(
    repo_id=repo,
    filename=fname,
    local_dir="/models",
    local_dir_use_symlinks=False,
)
print(f"✅ Saved to {path}")
PYEOF

echo "✅ Model download complete: ${DEST}"
ls -lh "${DEST}"
