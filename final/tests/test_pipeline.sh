#!/usr/bin/env bash
# End-to-end test on synthetic data (planted signal). Numbers it prints are NOT results.
# Runs in a temporary copy of the code, so the real final/out/ and report/ are never touched.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cp -r "$REPO/src" "$REPO/final" "$TMP/"
cd "$TMP/final"
rm -rf out && mkdir out
python tests/make_synthetic.py "$TMP/data"
bash run_all.sh "$TMP/data" --quick > "$TMP/log.txt" 2>&1 || { tail -30 "$TMP/log.txt"; exit 1; }
python - <<'PY'
import pandas as pd
m = pd.read_csv("out/vol_metrics.csv").set_index("model")
assert m.loc["mlp_text", "test_mse"] < m.loc["mlp_fund", "test_mse"], "text model missed the planted signal"
ab = pd.read_csv("out/ablation.csv").set_index("sections")
assert ab.loc["1A", "val_mse"] < ab.loc["7", "val_mse"], "ablation should find the signal in Item 1A"
print("PIPELINE TEST PASSED (synthetic data)")
PY
