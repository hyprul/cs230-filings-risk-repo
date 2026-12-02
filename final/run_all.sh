#!/usr/bin/env bash
# Reproduce every result in the final report from the unzipped cs230_full data.
#   bash run_all.sh /path/to/cs230_full          (~30-60 min on a laptop CPU)
#   bash run_all.sh /path/to/cs230_full --quick  (small grid, for a smoke test)
set -euo pipefail
cd "$(dirname "$0")"
DATA="${1:?usage: bash run_all.sh DATA_DIR [--quick]}"; shift || true
mkdir -p out
python build_panel.py "$DATA"
python run_models.py "$DATA" "$@"
python run_sharpe.py "$DATA" "$@"
python run_backtest.py
python run_by_year.py
python make_report_assets.py "$DATA" ../report
echo "Done: tables and figures are in ../report/"
