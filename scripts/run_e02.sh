#!/usr/bin/env bash
# Full E02 run on one 24 GB GPU (RTX 4090 on Vast.ai: about 45 minutes).
# Clips -> trajectories in every stream -> imagined futures -> the same streams on them -> packed arrays.
set -uo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
[ -f /workspace/clips/clips.json ] || python -m hg.clips --out /workspace/clips
for m in vjepa2 cosmos_reason cosmos_gen; do
  python -m hg.extract_e02 --model $m --conds orig,rev,shuf,static,dense
done
python -m hg.extract_e02 --model cosmos_imagine
for m in vjepa2 cosmos_reason cosmos_gen; do
  python -m hg.extract_e02 --model $m --conds recon,imag1,imag2
done
python -m hg.extract_e02 --model pack
echo RUN-DONE
