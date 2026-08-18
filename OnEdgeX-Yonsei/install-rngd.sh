#!/usr/bin/env bash
# Install the RNGD / Furiosa stack.
#
# Exists because requirements-rngd.txt MUST be installed with --no-deps, and pip
# refuses --no-deps inside a requirements file, so there is no way to enforce it
# from the file itself. Running `pip install -r requirements-rngd.txt` directly
# fails with ResolutionImpossible -- furiosa-models 2026.2.0 pins
# furiosa-torch==2026.2.0 while the rest of the SDK is 2026.3.0.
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

echo "[2/2] Furiosa SDK (--no-deps: the SDK's own pins are mutually unsatisfiable)"
"$PYTHON" -m pip install -r requirements-rngd.txt --no-deps "${EXTRA_ARGS[@]}"
echo

echo "Done. 'pip check' will report furiosa-models/furiosa-native-runtime version"
echo "mismatches -- that is expected and documented in requirements-rngd.txt."
