#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3,11) else "Install Python 3.11 or newer.")'
  python3 -m venv .venv
fi
if ! cmp -s requirements.txt .venv/requirements.installed; then
  .venv/bin/python -m pip install -r requirements.txt
  cp requirements.txt .venv/requirements.installed
fi
exec .venv/bin/python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.headless false
