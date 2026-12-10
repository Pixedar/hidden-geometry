#!/usr/bin/env bash
# Full E01 run on one 24 GB GPU (tested on an RTX 4090 rented on Vast.ai).
# Extraction takes about 15 minutes, the analysis a few more on a many-core CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install -q -r requirements.txt
for m in vjepa2 cosmos_reason cosmos_gen; do
  python -m hg.extract --model "$m" --out acts
done
python -m hg.analyze --acts acts --out results
python -m hg.figures --res results --out docs/figures
