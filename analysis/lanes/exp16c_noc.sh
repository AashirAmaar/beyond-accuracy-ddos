#!/bin/bash
# EXP16c addendum (plan experiments/EXP16c_card_v2_phase.md §5; author request 2026-12-01): CARD v2 without C, and
# without C and the window columns, on validation only; then criteria and phase strata with every EXP16c arm.
# Launch from a worktree W of the commit that holds this file:
#   systemd-run --user --slice=p1b.slice --unit=p1b-lane-noc -p MemoryMax=256M -p OOMScoreAdjust=800 \
#     -E W=$W -E RES=$RES /bin/bash $W/analysis/lanes/exp16c_noc.sh
set -u; cd "$W"
B=$RES/2026-12-01_EXP16b_card_v2; C=$RES/2026-12-01_EXP16c; n() { echo "$RES/2026-12-01_EXP16c_noC_$1"; }
LOG=$RES/2026-12-01_EXP16c_lane_noc.log
say() { echo "=== $(date -Is) $*" >> "$LOG"; }
say "noC lane start, commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain --untracked-files=no | wc -l)"
SC=""
for x in "noC RF+HS+RESPnc+COH" "noshared RF+HS+RESPnc+COHc"; do set -- $x
  SC="$SC $(n final_val_$1)"; say "[v2n_final_$1, cap 6656M] groups $2"
  bash analysis/lanes/job.sh v2n_final_$1 6656M "$LOG" -- .venv/bin/python run.py --stages card_v2 --out $(n final_val_$1) \
    --args "final --elem ${B}_extract --audit ${B}_audit --tuned ${B}_tune --groups $2 --calib none --name v2n_$1" \
    || { say "FAILED v2n_final_$1"; exit 1; }
done
F=$RES/2026-11-30_EXP16_final
ALL="${B}_final_val_calib_none ${B}_final_val_card_v2 $(ls -d ${C}_final_val_* | tr '\n' ' ') $SC ${F}_RF-history ${F}_transformer ${F}_count_frozen ${F}_card"
bash analysis/lanes/job.sh v2n_noc_criteria_val 3G "$LOG" -- .venv/bin/python run.py --stages nsb2p_criteria --out $(n criteria_val) \
  --args "--eval-role val --card card_v2_calib_none --scores $ALL" || { say "FAILED criteria_val"; exit 1; }
bash analysis/lanes/job.sh v2n_noc_phase_val 3G "$LOG" -- .venv/bin/python run.py --stages card_v2_phase --out $(n phase_val) \
  --args "--criteria $(n criteria_val) --scores $ALL" || { say "FAILED phase_val"; exit 1; }
say "noC lane: done"
