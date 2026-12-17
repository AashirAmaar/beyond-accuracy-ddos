#!/bin/bash
# Kitsune lane (author decision 2026-11-30): the selected size (max AE 10, 2026-11-30_EXP17_tune_kitsune_15of19), masked
# input only, on the smaller subset experiments/nsb2p/kitsune_subset_dev_small.csv (rule: kitsune_subset_small.py,
# KITSUNE_SUBSET.md addendum), at nice 19 with a hard limit of 72 h from launch. Elements the search already computed at
# size 10 are copied first: a one-KitNET pass reproduces them bit for bit (dev profile 2026-11-30). If the final finishes,
# a second criteria rehearsal adds Kitsune's scores to the final-lane-c scores (after "final c: rehearsal done"). If the
# limit stops it, Kitsune is dropped from the main comparison (the reason goes to the paper). Launch from a worktree W
# of the commit that holds this file:
#   systemd-run --user --slice=p1b.slice --unit=p1b-lane-kitsune -p MemoryMax=256M -p OOMScoreAdjust=800 \
#     -E W=$W -E RES=$RES -E J=<jobs> -E CAP=<cap> /bin/bash $W/analysis/lanes/exp17_kitsune_small.sh
set -u; cd "$W"
START=$(date +%s); LIMIT=$((72 * 3600))
n() { echo "$RES/2026-11-30_$1"; }
LOG=$(n EXP17_lane_kitsune).log; FLOG=$(n EXP16_lane_final_c).log
say() { echo "=== $(date -Is) $*" >> "$LOG"; }
OUT=$(n EXP17_final_kitsune_masked_small); KIT=$(n EXP17_tune_kitsune_15of19); SMALL=$W/experiments/nsb2p/kitsune_subset_dev_small.csv
say "kitsune lane start, commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain --untracked-files=no | wc -l), jobs $J, cap $CAP"
mkdir -p $OUT/elements/masked
for sid in $(tail -n +2 $SMALL | cut -d, -f1); do
  f=$KIT/elements/masked/${sid}__m10.npz
  [ -f $f ] && cp -p $f $OUT/elements/masked/ && echo "$sid" >> $OUT/elements_copied_from_tune.txt
done
say "copied $(wc -l < $OUT/elements_copied_from_tune.txt 2>/dev/null || echo 0) cached size-10 elements from $(basename $KIT)"
say "[final_kitsune_masked_small, cap $CAP, nice 19, limit 72 h]"
NICE=19 MAXSEC=$((LIMIT - ($(date +%s) - START))) bash analysis/lanes/job.sh final_kitsune_masked_small "$CAP" "$LOG" -- \
  .venv/bin/python run.py --stages kitsune --out $OUT --args "final --tuned $KIT --name Kitsune_masked --subset $SMALL --jobs $J" \
  || { say "kitsune: stop (final failed or hit the 72 h limit); Kitsune dropped from the main comparison"; exit 1; }
until grep -q "final c: rehearsal done" "$FLOG" 2>/dev/null; do sleep 120; done
SC=$(cat $(n EXP16_final_c_scores.txt))
say "[criteria_rehearsal_kitsune, cap 3G]"
NICE=19 bash analysis/lanes/job.sh criteria_rehearsal_kitsune 3G "$LOG" -- .venv/bin/python run.py --stages nsb2p_criteria \
  --out $(n EXP17_final_criteria_rehearsal_kitsune) --args "--eval-role test --scores $SC $OUT" || say "FAILED criteria_rehearsal_kitsune"
say "kitsune: done"
