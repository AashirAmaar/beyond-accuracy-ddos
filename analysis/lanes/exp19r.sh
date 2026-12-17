#!/bin/bash
# EXP19r lane (D37, author 2026-12-05; plan experiments/EXP19_final_sealed.md §8): the Transformer's split seed 789
# re-scored on sealed after the cache-key fix, the bitwise checks, the five-seed Transformer folder, then gate,
# criteria and report into new folders, and the diff against the 2026-12-01 report. Any failed step stops the lane.
# Launch from a worktree W of the commit that holds this file:
#   systemd-run --user --slice=p1b.slice --unit=p1b-lane-x19r -p MemoryMax=256M -p OOMScoreAdjust=800 \
#     -E W=$W -E RES=$RES -E NSB_FINAL_RUN=<sha256 of CRITERIA.md> /bin/bash $W/analysis/lanes/exp19r.sh
set -u; cd "$W"
HEAVY=6656M
KEY=$(sha256sum experiments/nsb2p/CRITERIA.md | cut -c1-64)
[ "${NSB_FINAL_RUN:-}" = "$KEY" ] || { echo "needs NSB_FINAL_RUN = $KEY" >&2; exit 1; }
O=$RES/2026-12-01_EXP19_; P=$RES/2026-12-05_EXP19r_
LOG=${P}lane.log; X=x19r
say() { echo "=== $(date -Is) $*" >> "$LOG"; }
fail() { say "FAILED $*"; exit 1; }
job() { local name=$1 cap=$2; shift 2; say "[$name, cap $cap] $*"
        bash analysis/lanes/job.sh "${X}_$name" "$cap" "$LOG" -- env NSB_FINAL_RUN="$NSB_FINAL_RUN" "$@" || fail "$name"; }
run() { local name=$1 cap=$2; shift 2; job "$name" "$cap" .venv/bin/python run.py "$@"; }
say "EXP19r lane start, commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain --untracked-files=no | wc -l), key $KEY"
[ -z "$(systemctl --user list-units --state=active --no-legend 'p1b-*' | grep -v p1b-lane-x19r)" ] || fail "another p1b unit is active"

EV="--eval-units ${O}units/units.parquet --eval-feat ${O}features --eval-role test --eval-name sealed"
# 1. Transformer, split seed 789 only (both train parts; "val" and "sealed" targets), fixed cache key
run final_transformer_s789 $HEAVY --stages nsb2p_transformer --out ${P}final_transformer_s789 \
  --args "final --tuned $RES/2026-11-27_EXP17_tune_transformer_r2 $EV --seeds 789"
# 2. bitwise checks (plan §8.3 (a)-(c))
run check_scores 4G --stages exp19r --out ${P}check_scores --args "check_scores --old ${O}final_transformer --new ${P}final_transformer_s789 --units ${O}units/units.parquet --seed 789 --collided-with 456"
# 3. five-seed Transformer folder: seeds 42, 123, 456, 1024 copied from EXP19, seed 789 from step 1 (MANIFEST.tsv)
run final_transformer 2G --stages exp19r --out ${P}final_transformer --args "assemble --old ${O}final_transformer --new ${P}final_transformer_s789 --seed 789"
# 4. the EXP19 score list with only the Transformer folder replaced (same order)
ALL=$(cat ${O}final_scores.txt | sed "s#${O}final_transformer#${P}final_transformer#")
ALL="$ALL ${O}final_Kitsune_masked ${O}final_Kitsune_raw"
[ $(echo $ALL | tr ' ' '\n' | grep -c "${P}final_transformer$") -eq 1 ] || fail "score list"
[ $(echo $ALL | tr ' ' '\n' | grep -c "${O}final_transformer$") -eq 0 ] || fail "score list (old Transformer still in)"
echo "$ALL" > ${P}final_scores.txt
run gate 4G --stages exp19_gate --out ${P}gate --args "--scores $ALL --eval-units ${O}units/units.parquet --eval-role test --eval-name sealed --kitsune-dev-subset $W/experiments/nsb2p/kitsune_subset_dev_small.csv --kitsune-eval-subset $W/experiments/nsb2p/kitsune_subset_sealed_small.csv"
run criteria 4G --stages nsb2p_criteria --out ${P}criteria --args "--scores $ALL --eval-units ${O}units/units.parquet --eval-role test --eval-name sealed --card card_v2_calib_none"
run report 6G --stages exp19_report --out ${P}report --args "--scores $ALL --eval-units ${O}units/units.parquet --eval-role test --eval-name sealed --criteria ${P}criteria --audit ${O}audit_v2 --timing ${O}timing --kitsune-pair $RES/2026-12-01_EXP17_masked_sanity_kitsune"
# 5. what changed against the 2026-12-01 report (plan §8.3 (d)); reported whatever the verdicts show
run diff_report 2G --stages exp19r --out ${P}diff_report --args "diff_report --old-report ${O}report --new-report ${P}report --old-criteria ${O}criteria --new-criteria ${P}criteria"
say "EXP19r lane: done"
