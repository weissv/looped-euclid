#!/bin/bash
# Everything on a Mac with one command: environment, checks, commit and push, training.
#   bash scripts/mac.sh [stage] [commit message]        stage: feasibility (default), recipe1, controls, main, ...
# Safe to run again: finished runs are skipped, interrupted ones continue.
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-feasibility}"
MESSAGE="${2:-Before stage $STAGE}"

echo "== 1. Python environment"
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then uv venv --python 3.12 --seed .venv
  else
    PY=""
    for p in python3.13 python3.12 python3.11 python3.10 python3; do
      if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then PY="$p"; break; fi
    done
    [ -n "$PY" ] || { echo "Python 3.10 or newer is needed: brew install python@3.12"; exit 1; }
    "$PY" -m venv .venv
  fi
fi
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python -c "import torch; print('torch', torch.__version__, '| Apple GPU:', torch.backends.mps.is_available())"

echo "== 2. Tests"
.venv/bin/python -m pytest -q tests

echo "== 3. Commit and push, before any full-size run"
if [ -n "$(git status --porcelain)" ]; then
  if git config user.name >/dev/null && git config user.email >/dev/null; then
    git add -A
    git commit -q -m "$MESSAGE"
    git log -1 --format='committed %h as %an <%ae>'
  else
    echo "Git does not know who you are, so nothing was committed. Set it and run again:"
    echo "  git config --global user.name  \"YOUR NAME\""
    echo "  git config --global user.email \"THE EMAIL OF YOUR GITHUB ACCOUNT\""
    exit 1
  fi
fi
# Never wait for a password here: a push without a saved login fails at once and training goes on.
GIT_TERMINAL_PROMPT=0 git push || echo "!! Not pushed: no saved GitHub login. Training goes on. Later: gh auth login, then git push"

echo "== 4. Training: $STAGE. Ctrl-C stops it, the same command continues"
KEEP=""; command -v caffeinate >/dev/null && KEEP="caffeinate -ims"
mkdir -p runs
$KEEP .venv/bin/python scripts/parallel.py --stage "$STAGE" 2>&1 | tee -a "runs/$STAGE.log"
