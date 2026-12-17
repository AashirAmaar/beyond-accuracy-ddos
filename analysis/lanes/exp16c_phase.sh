#!/bin/bash
# EXP16c phase-cue checks of CARD v2 (plan experiments/EXP16c_card_v2_phase.md; author request 2026-12-01). Validation
# only. Nine validation-only fits (calib none, HistGB defaults, EXP16b's extract and audit), criteria C1-C3 on
# validation with CARD v2 = card_v2_calib_none, then the phase strata and the verdict. One heavy job at a time.
# Launch from a worktree W of the commit that holds this file:
#   systemd-run --user --slice=p1b.slice --unit=p1b-lane-phase -p MemoryMax=256M -p OOMScoreAdjust=800 \
#     -E W=$W -E RES=$RES /bin/bash $W/analysis/lanes/exp16c_phase.sh
set -u; cd "$W"
B=$RES/2026-12-01_EXP16b_card_v2; n() { echo "$RES/2026-12-01_EXP16c_$1"; }
LOG=$RES/2026-12-01_EXP16c_lane_phase.log
say() { echo "=== $(date -Is) $*" >> "$LOG"; }
say "phase lane start, commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain --untracked-files=no | wc -l)"
SC=""
for x in "RF RF" "RF_HS RF+HS" "RF_HSc RF+HSc" "RF_RESP RF+RESP" "RF_COH RF+COH" "RF_PH RF+PH" \
         "nopop RF+HS+RESP+COHnp" "nowin RF+HS+RESP+COHc" "nocoh RF+HS+RESP"; do set -- $x
  SC="$SC $(n final_val_$1)"; say "[v2n_final_$1, cap 6656M] groups $2"
  bash analysis/lanes/job.sh v2n_final_$1 6656M "$LOG" -- .venv/bin/python run.py --stages card_v2 --out $(n final_val_$1) \
    --args "final --elem ${B}_extract --audit ${B}_audit --tuned ${B}_tune --groups $2 --calib none --name v2n_$1" \
    || { say "FAILED v2n_final_$1"; exit 1; }
done
F=$RES/2026-11-30_EXP16_final
ALL="${B}_final_val_calib_none ${B}_final_val_card_v2 $SC ${F}_RF-history ${F}_transformer ${F}_count_frozen ${F}_card"
say "[criteria_val, cap 3G]"
bash analysis/lanes/job.sh v2n_criteria_val 3G "$LOG" -- .venv/bin/python run.py --stages nsb2p_criteria --out $(n criteria_val) \
  --args "--eval-role val --card card_v2_calib_none --scores $ALL" || { say "FAILED criteria_val"; exit 1; }
say "[phase_val, cap 3G]"
bash analysis/lanes/job.sh v2n_phase_val 3G "$LOG" -- .venv/bin/python run.py --stages card_v2_phase --out $(n phase_val) \
  --args "--criteria $(n criteria_val) --scores $ALL" || { say "FAILED phase_val"; exit 1; }
say "phase lane: done"
