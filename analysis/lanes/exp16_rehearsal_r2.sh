#!/bin/bash
# Criteria rehearsal, second attempt (2026-11-30): the first (final lane c, 21:58) was killed at its 6.5 GB cap while
# loading all ~480 score files; nsb2p_criteria.py now reads each file when used (same values). Waits for final lane c
# to finish (its card audits hold the 6.5 GB slot), then runs the rehearsal on the same score folders.
#   systemd-run --user --slice=p1b.slice --unit=p1b-lane-rehearsal -p MemoryMax=256M -p OOMScoreAdjust=800 \
#     -E W=$W -E RES=$RES /bin/bash $W/analysis/lanes/exp16_rehearsal_r2.sh
set -u; cd "$W"
LOG=$RES/2026-11-30_EXP16_lane_final_c.log
say() { echo "=== $(date -Is) $*" >> "$LOG"; }
until grep -q "final c: done" "$LOG"; do sleep 60; done
say "rehearsal r2 start, commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain --untracked-files=no | wc -l)"
bash analysis/lanes/job.sh final_criteria_rehearsal_r2 6656M "$LOG" -- .venv/bin/python run.py --stages nsb2p_criteria \
  --out $RES/2026-11-30_EXP16_final_criteria_rehearsal_r2 --args "--eval-role test --scores $(cat $RES/2026-11-30_EXP16_final_c_scores.txt)" \
  || say "FAILED final_criteria_rehearsal_r2"
say "rehearsal r2: done"
