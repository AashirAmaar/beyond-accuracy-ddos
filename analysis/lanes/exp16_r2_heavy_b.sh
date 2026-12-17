#!/bin/bash
# Replacement for the heavy lane of exp16_r2.sh from tune_lucid on (2026-11-27 23:xx). tune_lucid was killed at its
# 6.5 GB cap while loading (22:54, memcg OOM, contained): lucid_run.py kept the full fragment keys (824 bytes a
# fragment, 1.8M training fragments) and several float copies. lucid_run.py now keeps only packets and label for
# training/validation and normalises in place (bit-identical arrays, labels and shuffled order on 60 scenarios; see
# memory/decisions.md). Every other stage's code is unchanged from f735837. This lane runs from a worktree W of the
# commit that holds the fix: it waits for tune_seccdan (started by the old lane), sets the killed tune_lucid aside,
# then runs the rest of exp16_r2.sh unchanged (tune_lucid, tune_iforest, the final fits, rehearsal criteria, criterion 5),
# writing to the same heavy log. Launch:
#   systemd-run --user --slice=p1b.slice --unit=p1b-lane-heavy-b -p MemoryMax=256M -p OOMScoreAdjust=800 \
#     -E W=$W -E RES=$RES /bin/bash $W/analysis/lanes/exp16_r2_heavy_b.sh
set -u; cd "$W"; T=2026-11-27; X=_r2
HEAVY=6656M
n() { echo "$RES/${T}_$1$X"; }
LOG=$(n EXP16_lane_heavy).log; LLOG=$(n EXP16_lane_light).log
say() { echo "=== $(date -Is) $*" >> "$LOG"; }
run() {   # run NAME CAP run.py-arguments...
  local name=$1 cap=$2; shift 2
  say "[$name, cap $cap] run.py $*"
  bash analysis/lanes/job.sh "$name$X" "$cap" "$LOG" -- .venv/bin/python run.py "$@" || say "FAILED $name"
}
REF=$(n EXP17_tune_RF-history); SUB=$(n EXP16_card_sub)
say "heavy lane b start (replaces p1b-lane-heavy), commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain --untracked-files=no | wc -l)"
while systemctl --user is-active -q p1b-tune_seccdan_r2; do sleep 30; done
grep -q "=== unit p1b-tune_seccdan_r2: exit 0" "$LOG" || { say "heavy: stop (tune_seccdan failed)"; exit 1; }
d=$(n EXP17_tune_lucid); mv "$d" "${d}_killed1"
printf '# Interrupted, not citable\n\nKilled at its 6656M memory cap at 22:54:50 while loading (memcg OOM), commit f735837. Replaced by %s (analysis/lanes/exp16_r2_heavy_b.sh).\n' "$(basename "$d")" > "${d}_killed1/INTERRUPTED.md"
say "moved failed attempt to $(basename "${d}_killed1")"
run tune_lucid $HEAVY --stages lucid --out $(n EXP17_tune_lucid) --args "tune --frag $(n EXP17_lucid_frag_masked)/frag --ref $REF"
run tune_iforest $HEAVY --stages iforest --out $(n EXP17_tune_iforest) --args "tune --vec $(n EXP17_iforest_vec_masked)/vec --ref $REF"
until grep -q "light: done" "$LLOG" 2>/dev/null; do sleep 60; done
say "heavy: tuning done"

# ---- final fits on dev and rehearsal (former exp16_final.sh)
TUNED="$REF $(n EXP16_tune_card) $(n EXP16_tune_count) $(n EXP17_tune_entropy) $(n EXP17_tune_transformer)"
for m in XGBoost LightGBM CatBoost LogReg RF; do TUNED="$TUNED $(n EXP17_tune_$m)"; done
TUNED="$TUNED $(n EXP17_tune_lucid) $(n EXP17_tune_seccdan) $(n EXP17_tune_kitsune) $(n EXP17_tune_iforest)"
run final_selection $HEAVY --stages nsb2p_selection --out $(n EXP16_final_selection) --args "--tuned $TUNED"
[ -s $(n EXP16_final_selection)/selection.csv ] || { say "heavy: stop (no selection)"; exit 1; }
SC=""
fin() { local slug=$1; shift; SC="$SC $(n EXP16_final_$slug)"; run final_$slug $HEAVY "$@" --out $(n EXP16_final_$slug); }
fin card --stages card_train --args "final --method card --sub $SUB --tuned $(n EXP16_tune_card)"
fin card_nopop --stages card_train --args "final --method card_nopop --sub $SUB --tuned $(n EXP16_tune_card)"
fin count_frozen --stages card_train --args "final --method count_frozen --sub $SUB"
fin count --stages card_train --args "final --method count --sub $SUB --tuned $(n EXP16_tune_count)"
fin card_bytes --stages card_train --args "final --method card --mode bytes --sub $(n EXP16_card_sub_bytes) --tuned $(n EXP16_tune_card)"
fin RF-history --stages nsb2p_tabular --args "final --model RF-history --input nolen --tuned $REF"
fin transformer --stages nsb2p_transformer --args "final --tuned $(n EXP17_tune_transformer)"
for m in XGBoost LightGBM CatBoost LogReg RF; do for i in nolen raw; do
  fin ${m}_$i --stages nsb2p_tabular --args "final --model $m --input $i --tuned $(n EXP17_tune_$m)"; done; done
fin entropy --stages entropy --args "final --tuned $(n EXP17_tune_entropy)"
for i in masked raw; do
  fin lucid_$i --stages lucid --args "final --frag $(n EXP17_lucid_frag_$i)/frag --tuned $(n EXP17_tune_lucid) --name LUCID_$i"
  fin seccdan_$i --stages seccdan --args "final --bif $(n EXP17_seccdan_bif_$i)/bif --tuned $(n EXP17_tune_seccdan) --name SecCDAN_$i"
  fin kitsune_$i --stages kitsune --args "final --tuned $(n EXP17_tune_kitsune) --name Kitsune_$i --jobs 4"
  fin iforest_$i --stages iforest --args "final --vec $(n EXP17_iforest_vec_$i)/vec --tuned $(n EXP17_tune_iforest) --name iForest_$i"
done
run final_criteria_rehearsal $HEAVY --stages nsb2p_criteria --out $(n EXP16_final_criteria_rehearsal) --args "--eval-role test --scores$SC"
for s in 42 123 456 789 1024; do
  run final_card_audit_test_$s $HEAVY --stages card_audit --out $(n EXP16_final_card_audit_test_$s) --args "--feat-train $RES/2026-11-25_EXP15_nsb2p_dev_features --feat-eval $RES/2026-11-25_EXP15_nsb2p_dev_features --scenarios-eval $W/experiments/nsb2p/scenarios_dev.csv --seed $s --eval-role test --jobs 4"
done
say "heavy: done"
