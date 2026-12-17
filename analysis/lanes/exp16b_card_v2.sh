#!/bin/bash
# EXP16b CARD v2 lane (plan experiments/EXP16b_card_v2.md; author request 2026-12-01): extract -> audit -> tune ->
# validation-only finals (v2 + ablation) -> criteria on validation. One heavy job at a time, cap 6656M.
# Launch from a worktree W of the commit that holds this file:
#   systemd-run --user --slice=p1b.slice --unit=p1b-lane-v2 -p MemoryMax=256M -p OOMScoreAdjust=800 \
#     -E W=$W -E RES=$RES /bin/bash $W/analysis/lanes/exp16b_card_v2.sh
set -u; cd "$W"
HEAVY=6656M
n() { echo "$RES/2026-12-01_EXP16b_card_v2_$1"; }
LOG=$RES/2026-12-01_EXP16b_lane_card_v2.log
say() { echo "=== $(date -Is) $*" >> "$LOG"; }
run() { local name=$1 cap=$2; shift 2; say "[$name, cap $cap] run.py $*"
        bash analysis/lanes/job.sh "$name" "$cap" "$LOG" -- .venv/bin/python run.py "$@" || { say "FAILED $name"; exit 1; }; }
say "card v2 lane start, commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain --untracked-files=no | wc -l)"
EL=$(n extract); AU=$(n audit); TU=$(n tune); REF=$RES/2026-11-27_EXP17_tune_RF-history_r2
run v2_extract 4G --stages card_v2 --out $EL --args "extract --jobs 4"
run v2_audit 4G --stages card_v2 --out $AU --args "audit --elem $EL"
run v2_tune $HEAVY --stages card_v2 --out $TU --args "tune --elem $EL --audit $AU --ref $REF"
SC=""
fin() { local slug=$1; shift; SC="$SC $(n final_val_$slug)"; run v2_final_$slug $HEAVY --stages card_v2 --out $(n final_val_$slug) --args "final --elem $EL --audit $AU --tuned $TU $*"; }
fin card_v2 --name card_v2
fin RF --groups RF --name card_v2_RF
fin RF_HS --groups RF+HS --name card_v2_RF_HS
fin RF_RESP --groups RF+RESP --name card_v2_RF_RESP
fin RF_COH --groups RF+COH --name card_v2_RF_COH
CAL=$(.venv/bin/python -c "import json;print('none' if json.load(open('$TU/card_v2/selection.json'))['config']['calib']=='protocol' else 'protocol')")
fin calib_$CAL --calib $CAL --name card_v2_calib_$CAL
F=$RES/2026-11-30_EXP16_final
run v2_criteria_val 3G --stages nsb2p_criteria --out $(n criteria_val) --args "--eval-role val --card card_v2 --scores$SC ${F}_RF-history ${F}_transformer ${F}_count_frozen ${F}_card"
say "card v2: done"
