#!/bin/bash
cd "$(dirname "$0")"
[ -d venv ] || python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python setup_assets.py || exit 1
python build_demo_assets.py
python bootstrap_models.py   # trains every model once (first run only)
(sleep 4; xdg-open http://127.0.0.1:5000/studio 2>/dev/null || open http://127.0.0.1:5000/studio) &
python app.py
