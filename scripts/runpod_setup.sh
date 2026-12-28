#!/usr/bin/env bash
# One-command RunPod setup for FLUX.3 Klein Manga Screentone training.
#
# Prerequisites on RunPod:
#   1. Copy your local rclone.conf to /workspace/rclone.conf (remote named "gdrive", or set RCLONE_REMOTE)
#   2. Export HF_TOKEN=hf_... (needed for DINOv3 draft filter & gated BFL repos)
#
# Usage:
#   export HF_TOKEN="hf_..."
#   bash /workspace/ai-toolkit/scripts/runpod_setup.sh
#
# Optional env overrides:
#   RUN_NAME=flux3_manga_screentone_v1
#   DRIVE_DIR=moss-training
#   RCLONE_REMOTE=gdrive
#   RCLONE_CONFIG=/workspace/rclone.conf
#   NHR_NUM_SAMPLES=4000
#   STEPS=10000
#   SYNC_INTERVAL=300   # seconds between background checkpoint syncs to Drive

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_NAME="${RUN_NAME:-flux3_manga_screentone_v1}"
DRIVE_DIR="${DRIVE_DIR:-moss-training}"
RCLONE_REMOTE="${RCLONE_REMOTE:-gdrive}"
export RCLONE_CONFIG="${RCLONE_CONFIG:-/workspace/rclone.conf}"
NHR_NUM_SAMPLES="${NHR_NUM_SAMPLES:-4000}"
STEPS="${STEPS:-10000}"
SYNC_INTERVAL="${SYNC_INTERVAL:-300}"

DATA_DIR="/tmp/data"
OUTPUT_DIR="/workspace/output"
WEIGHTS_DST="${REPO_DIR}/toolkit/manga_lineart_dataloader_pack/weights"
CSP_DST="/tmp/CSPMangaFilter"
NHR_DST="${DATA_DIR}/nhr_edit_subset"

echo "=== [1/6] Checking tools (rclone, tmux) & credentials ==="
if ! command -v rclone >/dev/null 2>&1; then
  curl -fsSL https://rclone.org/install.sh | bash
fi
if ! command -v tmux >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq tmux >/dev/null
fi
if [[ ! -f "${RCLONE_CONFIG}" ]]; then
  echo "ERROR: rclone config not found at ${RCLONE_CONFIG}"
  echo "Run 'rclone config' on your PC (create remote '${RCLONE_REMOTE}') and copy rclone.conf to ${RCLONE_CONFIG}."
  exit 1
fi
if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "WARNING: HF_TOKEN is not set. Set 'export HF_TOKEN=hf_...' before launching training."
fi

echo "=== [2/6] Installing Python dependencies ==="
pip install -q -r "${REPO_DIR}/requirements_base.txt" pyarrow

echo "=== [3/6] Pulling ONLY required archives from ${RCLONE_REMOTE}:${DRIVE_DIR} ==="
mkdir -p "${DATA_DIR}" "${OUTPUT_DIR}" "${WEIGHTS_DST}"

# 1. Manga dataset tar (required)
if [[ ! -d "${DATA_DIR}/mangads_flat" ]] || [[ -z "$(ls -A "${DATA_DIR}/mangads_flat" 2>/dev/null || true)" ]]; then
  echo " - Downloading mangads_flat.tar..."
  rclone copy "${RCLONE_REMOTE}:${DRIVE_DIR}/mangads_flat.tar" /tmp/ -P --transfers 4
  echo " - Extracting mangads_flat.tar to ${DATA_DIR}..."
  tar -xf /tmp/mangads_flat.tar -C "${DATA_DIR}"
  rm -f /tmp/mangads_flat.tar
fi
if [[ -d "${DATA_DIR}/mangads_flat" ]]; then
  MANGA_ROOT="${DATA_DIR}/mangads_flat"
else
  MANGA_ROOT="${DATA_DIR}"
fi
echo " - Manga root: ${MANGA_ROOT}"

# 2. Manga dataloader weights tar.gz (required)
if [[ ! -f "${WEIGHTS_DST}/erika.pth" ]]; then
  echo " - Downloading manga_lineart_dataloader_pack.tar.gz..."
  rclone copy "${RCLONE_REMOTE}:${DRIVE_DIR}/manga_lineart_dataloader_pack.tar.gz" /tmp/ -P
  rm -rf /tmp/_tmp_pack && mkdir -p /tmp/_tmp_pack
  tar -xf /tmp/manga_lineart_dataloader_pack.tar.gz -C /tmp/_tmp_pack
  find /tmp/_tmp_pack -type f \( -name "*.npz" -o -name "*.pth" -o -name "*.pt" -o -name "*.safetensors" \) -exec cp {} "${WEIGHTS_DST}/" \;
  rm -rf /tmp/_tmp_pack /tmp/manga_lineart_dataloader_pack.tar.gz
fi
echo " - Weights ready: $(ls "${WEIGHTS_DST}" | tr '\n' ' ')"

# 3. Private CSPMangaFilter.tar.gz (optional)
CSP_ACTIVE_DIR=""
if rclone lsf "${RCLONE_REMOTE}:${DRIVE_DIR}/CSPMangaFilter.tar.gz" >/dev/null 2>&1; then
  if [[ ! -f "${CSP_DST}/screentone.py" ]]; then
    echo " - Downloading optional CSPMangaFilter.tar.gz..."
    rclone copy "${RCLONE_REMOTE}:${DRIVE_DIR}/CSPMangaFilter.tar.gz" /tmp/ -P
    mkdir -p "${CSP_DST}"
    tar -xf /tmp/CSPMangaFilter.tar.gz -C "${CSP_DST}"
    rm -f /tmp/CSPMangaFilter.tar.gz
  fi
  FOUND_CSP="$(find "${CSP_DST}" -maxdepth 3 -name "screentone.py" -printf "%h\n" | head -n 1 || true)"
  if [[ -n "${FOUND_CSP}" ]]; then
    CSP_ACTIVE_DIR="${FOUND_CSP}"
    echo " - CSP Screentone ready: ${CSP_ACTIVE_DIR}"
  fi
else
  echo " - CSPMangaFilter.tar.gz not found on Drive (optional, skipping)"
fi

echo "=== [4/6] Pulling existing checkpoints (if resuming ${RUN_NAME}) ==="
rclone copy "${RCLONE_REMOTE}:${DRIVE_DIR}/output/${RUN_NAME}" "${OUTPUT_DIR}/${RUN_NAME}" -P --transfers 4 || true

echo "=== [5/6] Preparing NHR-Edit subset (${NHR_NUM_SAMPLES} samples) ==="
if [[ ! -f "${NHR_DST}/metadata.jsonl" ]]; then
  python3 "${REPO_DIR}/scripts/prepare_nhr_edit_subset.py" \
    --out-dir "${NHR_DST}" \
    --num-samples "${NHR_NUM_SAMPLES}" \
    --min-unchanged-frac 0.45 \
    --unchanged-tol 6.0
else
  echo " - Using existing NHR-Edit subset at ${NHR_DST}"
fi

echo "=== [6/6] Writing RunPod training config ==="
CFG_OUT="${REPO_DIR}/config/${RUN_NAME}.yaml"
python3 - <<PYEOF
import yaml
from pathlib import Path

src = Path("${REPO_DIR}/config/examples/train_lora_flux3_klein_manga_screentone.yaml")
cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
cfg["config"]["name"] = "${RUN_NAME}"
proc = cfg["config"]["process"][0]
proc["training_folder"] = "${OUTPUT_DIR}"
proc["train"]["steps"] = int("${STEPS}")
ds = proc["datasets"][0]
ds["folder_path"] = "${MANGA_ROOT}"
ml = ds["manga_loader"]
ml["nhr_edit_path"] = "${NHR_DST}"
csp_dir = "${CSP_ACTIVE_DIR}"
if csp_dir:
    ml["csp_filter_path"] = csp_dir
    ml["csp_screentone_prob"] = 0.10
else:
    ml["csp_filter_path"] = None
    ml["csp_screentone_prob"] = 0.0

out = Path("${CFG_OUT}")
out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print("Wrote config:", out)
PYEOF

cat <<EOF

============================================================
Setup complete! Next steps:
============================================================
1. Start background Drive checkpoint sync (in a tmux pane or background):
   nohup bash -c 'while true; do RCLONE_CONFIG=${RCLONE_CONFIG} rclone copy ${OUTPUT_DIR}/${RUN_NAME} ${RCLONE_REMOTE}:${DRIVE_DIR}/output/${RUN_NAME} --transfers 4; sleep ${SYNC_INTERVAL}; done' > /tmp/rclone_sync.log 2>&1 &

2. Start training (recommended inside tmux):
   cd ${REPO_DIR}
   python3 run.py config/${RUN_NAME}.yaml
============================================================
EOF
