#!/usr/bin/env bash
# Inference launcher. Relative paths are resolved from clean_code/.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/inference.sh [--dry-run] --checkpoint PATH --images PATH [options]

Options (forwarded to inference.py):
  --targets PATH        Target images for NVS; omit for reconstruction only
  --output PATH          Output directory (default: outputs/inference)
  --height H --width W   Image size, multiples of 14 (default: 504 x 504)
  --device DEVICE        cuda, cuda:0, cpu, etc. (default: auto-detect)
  --with-target-state   Use dynamic state from --targets (default: state zeroed)
  --dry-run             Print the command without loading a model or running inference

Environment:
  PYTHON_BIN            Python executable (default: python)
  CUDA_VISIBLE_DEVICES  Select visible GPUs, e.g. CUDA_VISIBLE_DEVICES=0

Example (reconstruction and NVS):
  bash scripts/inference.sh --checkpoint weights/uni3d.pt --images examples/reference \
      --targets examples/target --output outputs/inference

Checkpoints may be weight files or checkpoint directories.
Novel-view synthesis requires target images to estimate the target cameras.
Omit --targets to disable NVS. Reconstruction always runs and is saved.
If only NVS images are needed, use the target_*.png outputs.
All relative paths start at clean_code/, regardless of the caller's directory.
EOF
}

args=()
dry_run=false
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry_run=true ;;
        *) args+=("$arg") ;;
    esac
done
if [[ ${#args[@]} -eq 0 ]]; then
    usage >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN=${PYTHON_BIN:-python}
export PYTHONUNBUFFERED=1
command=("$PYTHON_BIN" inference.py "${args[@]}")
printf 'Working directory: %s\nCommand: ' "$PWD"
printf '%q ' "${command[@]}"
printf '\n'
if "$dry_run"; then
    exit 0
fi
exec "${command[@]}"
