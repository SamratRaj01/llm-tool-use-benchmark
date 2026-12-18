#!/bin/sh
# Run everything that is still missing. Safe to stop and run again: saved answers are skipped.
cd "$(dirname "$0")" || exit 1
PY=.venv/bin/python
run() { caffeinate -i $PY experiment.py "$@" || exit 1; }

run --models medium --modes none native --repeats 3                              # the new 4B model
run --models small medium --modes directed --categories lookup --repeats 3       # follow-up: told to search first
run --models small big --modes none native --repeats 3                           # remaining repeats
$PY experiment.py --summary results/experiment/*.jsonl | tee results/summary_all.txt
