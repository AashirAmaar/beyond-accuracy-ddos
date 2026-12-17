#!/bin/bash
# EXP16b supplementary ablation (2026-12-01, decided after the tune, before any final of v2 was read): v2 and RF+HS
# without the SYN-ACK columns (group HSc; the simulated server never answers attack SYNs). Waits for the main lane
# ("card v2: done"), then the two validation-only finals and a criteria run on validation with every EXP16b arm.
# Launch from a worktree W of the commit that holds this file (systemd-run ... -E W=$W -E RES=$RES).
set -u; cd "$W"
n() { echo "$RES/2026-12-01_EXP16b_card_v2_$1"; }
LOG=$RES/2026-12-01_EXP16b_lane_card_v2.log
say() { echo "=== $(date -Is) $*" >> "$LOG"; }
until grep -q "card v2: done" "$LOG"; do grep -q "FAILED" "$LOG" && { say "supp: stop (main lane failed)"; exit 1; }; sleep 60; done
say "supp lane start, commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain --untracked-files=no | wc -l)"
EL=$(n extract); AU=$(n audit); TU=$(n tune)
for x in "RF_HSc RF+HSc" "noSA RF+HSc+RESP+COH"; do set -- $x
  say "[v2_final_$1, cap 6656M]"
  bash analysis/lanes/job.sh v2_final_$1 6656M "$LOG" -- .venv/bin/python run.py --stages card_v2 --out $(n final_val_$1) \
    --args "final --elem $EL --audit $AU --tuned $TU --groups $2 --name card_v2_$1" || { say "FAILED v2_final_$1"; exit 1; }
done
SC=$(ls -d $(n final_val_)* | tr '\n' ' '); F=$RES/2026-11-30_EXP16_final
say "[v2_criteria_val_all, cap 3G]"
bash analysis/lanes/job.sh v2_criteria_val_all 3G "$LOG" -- .venv/bin/python run.py --stages nsb2p_criteria --out $(n criteria_val_all) \
  --args "--eval-role val --card card_v2 --scores $SC ${F}_RF-history ${F}_transformer ${F}_count_frozen ${F}_card" || say "FAILED v2_criteria_val_all"
say "card v2 supp: done"
