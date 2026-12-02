#!/usr/bin/env bash
# Reproduce every number, table and figure in the milestone, then compile it.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out
python build_panel.py
python run_models.py
python run_diagnostics.py
python run_backtest.py
python make_report_assets.py
cd ../report && latexmk -pdf -interaction=nonstopmode main.tex > /dev/null && echo "Built report/main.pdf"
