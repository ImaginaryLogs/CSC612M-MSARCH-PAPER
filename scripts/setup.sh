#!/usr/bin/env bash
# First-time setup on Linux and WSL: the Python environment and the native build, the same
# as ./run.sh --build. (It used to run `uv sync`, which in a checkout shared with Windows
# would rebuild run.bat's .venv.) Options are passed on, e.g. --skip-cudaq.
set -euo pipefail
cd "$(dirname "$0")/.."

exec bash run.sh --build "$@"
