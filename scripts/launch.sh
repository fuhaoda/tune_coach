#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="$1"
shift
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"
python_bin=.venv/bin/python
if [[ ! -x "$python_bin" ]]; then
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || {
    echo "Install Python 3.10 or newer first." >&2
    exit 1
  }
  python3 -m venv .venv
fi

# Existing virtual environments need no installer or network on normal starts.
if ! "$python_bin" - "$mode" <<'PY'
from importlib.util import find_spec
import sys
required = ["numpy", "soxr", "soundfile", "librosa"]
required += (["PySide6", "pyqtgraph", "sounddevice"] if sys.argv[1] == "desktop"
             else ["fastapi", "uvicorn", "python_multipart", "websockets"])
sys.exit(not all(find_spec(item) for item in required))
PY
then
  "$python_bin" -m pip install -e ".[$mode]"
fi

if [[ "$mode" == desktop ]]; then
  exec "$python_bin" -m tune_coach "$@"
fi
(
  cd webapp
  if [[ ! -x node_modules/.bin/vite || package-lock.json -nt node_modules/.package-lock.json ]]; then
    npm ci
  fi
  if [[ ! -s dist/index.html ]] || [[ -n "$(find src public package*.json index.html vite.config.ts tsconfig*.json -newer dist/index.html -print -quit)" ]]; then
    npm run build
  fi
)
exec "$python_bin" -m tune_coach.web.server "$@"
