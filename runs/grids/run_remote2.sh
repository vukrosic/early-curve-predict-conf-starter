#!/bin/bash
# Runs every line of grid.txt (tag<TAB>args) with 2 trainers at once; appends JSON rows to runs/new.jsonl.
cd /root/early-curve-predict-starter
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
one() { tag="$1"; shift; nice -n 10 /opt/venv/bin/python testbed/train.py $@ --tag "$tag" 2>/dev/null | tail -1 >> runs/new.jsonl; }
export -f one
grep -v "^$" runs/grids/new_sched2.txt | while IFS=$'\t' read -r tag args; do
  grep -q "\"$tag\"" runs/new.jsonl 2>/dev/null && continue; echo "$tag $args"; done | xargs -P 2 -L 1 bash -c 'one "$@"' _
echo DONE >> runs/done2.flag
