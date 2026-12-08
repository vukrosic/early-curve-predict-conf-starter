#!/bin/sh
# Reruns 12 of the new 100-step runs (4 schedules x width 16 at rates 0.01 and 0.04, width 32 at 0.02; about 5 s each on one CPU core)
# and checks each final validation loss against grid.jsonl. The paper itself is analysis of stored traces: analysis/collect_curves, predict, summarize, figures.
set -e
cd "$(dirname "$0")"
[ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl --threads 1
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
