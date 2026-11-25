#!/usr/bin/env bash
# Single-node training launcher. All relative paths are relative to clean_code/.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/train.sh [--dry-run] [key=value ...]

Environment:
  PYTHON_BIN          Python executable in the installed environment (default: python)
  NPROC               Number of GPUs/processes (default: 4)
  CONFIG              Config path (default: configs/train/train.yaml)
  UNI3D_DATA_ROOT      Root of the prepared training datasets (see README)
  UNI3D_WEIGHTS_ROOT   Root of the pretrained weights (see README)
  UNI3D_OUTPUT_DIR     Training output directory (optional)

Examples:
  NPROC=4 bash scripts/train.sh
  NPROC=8 bash scripts/train.sh train.gradient_accumulation_steps=2
  bash scripts/train.sh log.resume=/path/to/checkpoint_282250
  bash scripts/train.sh --dry-run

Training settings come from the YAML. Explicit key=value arguments override them.
Relative config, data, weight and output paths are resolved from clean_code/.
EOF
}

overrides=()
dry_run=false
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry_run=true ;;
        *=*) overrides+=("$arg") ;;
        *) echo "Unknown argument: $arg (use key=value overrides or --help)." >&2; exit 2 ;;
    esac
done

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN=${PYTHON_BIN:-python}
NPROC=${NPROC:-4}
CONFIG=${CONFIG:-configs/train/train.yaml}
if [[ ! "$NPROC" =~ ^[1-9][0-9]*$ ]]; then
    echo "NPROC must be a positive integer." >&2
    exit 2
fi
if [[ ! -f "$CONFIG" ]]; then
    echo "Config not found: $CONFIG (relative paths start at $PWD)." >&2
    exit 2
fi
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export PYTHONUNBUFFERED=1
export OPENCV_IO_ENABLE_OPENEXR=1

# Invoke torch.distributed.run through the same interpreter as the installed dependencies.
command=("$PYTHON_BIN" -m torch.distributed.run --standalone "--nproc_per_node=$NPROC"
         train.py --config "$CONFIG")
command+=("${overrides[@]}")
printf 'Working directory: %s\nCommand: ' "$PWD"
printf '%q ' "${command[@]}"
printf '\n'
if "$dry_run"; then
    exit 0
fi
exec "${command[@]}"
