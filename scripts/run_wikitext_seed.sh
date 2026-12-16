#!/usr/bin/env bash
# Usage: bash scripts/run_wikitext_seed.sh <seed> [out_dir]
# Full WikiText-103 pipeline for one seed with the settings used for the reported results:
# train 20,000 steps, probe every checkpoint, run interventions on every 3rd checkpoint.
# Prepare the data first:  python -m tdi.prepare_data --config configs/base.yaml
# Takes roughly 7 hours on a laptop GPU (4.5 h training, 0.5 h probing, 2 h interventions).
set -euo pipefail
SEED=$1
OUT=${2:-$HOME/tdi-runs}
RUN="$OUT/base_seed${SEED}"
export PYTHONPATH=src
python3 -m tdi.train --config configs/base.yaml --seed "$SEED" --out-dir "$OUT"
python3 -m tdi.probing.run --run "$RUN" --n-examples 4000
python3 -m tdi.interventions.run --run "$RUN" --device mps --every 3 --n-examples 2000 --n-random 3
