#!/usr/bin/env bash
# Install the RNGD / Furiosa stack.
#
# Base requirements first, then the Furiosa SDK 2026.4.0 set. Both resolve with
# normal dependency resolution (the 2026.3.0 SDK needed --no-deps; 2026.4.0 does not).
#
# Usage:
#   ./install-rngd.sh              # install into the active environment
#   ./install-rngd.sh --dry-run    # show what would be installed

set -euo pipefail

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
EXTRA_ARGS=("$@")

if ! "$PYTHON" -c 'import sys' 2>/dev/null; then
    echo "error: '$PYTHON' is not runnable. Activate your environment first, or set PYTHON=..." >&2
    exit 1
fi

ENV_PATH="$("$PYTHON" -c 'import sys; print(sys.prefix)')"
echo "Installing into: $ENV_PATH"
echo

echo "[1/2] base requirements (with dependency resolution)"
"$PYTHON" -m pip install -r requirement.txt "${EXTRA_ARGS[@]}"
echo

echo "[2/2] Furiosa SDK 2026.4.0"
"$PYTHON" -m pip install -r requirements-rngd.txt "${EXTRA_ARGS[@]}"
echo

echo "Done. Check the NPU with: furiosa-smi info (driver/firmware must be 2026.4.0)"
