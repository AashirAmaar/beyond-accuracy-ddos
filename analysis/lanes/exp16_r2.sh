#!/bin/bash
# EXP16/EXP17 on dev, relaunch "r2" after the OOM of 2026-11-27 12:59 (plan §2.3, §2.10; memory/decisions.md 2026-11-27).
# Same stages and arguments as the interrupted queues (analysis/lanes/2026-11-27_interrupted/: exp16_queue.sh,
# queue2.sh, queue3.sh, lucid_extract.sh, exp16_final.sh), with fewer parallel workers, every stage in its own systemd
# unit (analysis/lanes/job.sh, AGENTS.md section 9) and every output in a new folder <date>_<EXPnn>_<slug>_r2.
#   heavy lane  one job at a time, MemoryMax 6.5 GB: CARD subsample, tuning of every method, then the final fits on
#               dev, the selection table, criteria 1-3 on the dev test groups (rehearsal, D30), criterion 5 per seed
#   light lane  one job at a time, MemoryMax 3 GB: LUCID / Sec-CDAN / iForest / CARD-bytes extractions, then Kitsune
# At most 6.5 + 3 = 9.5 GB, inside p1b.slice (MemoryMax 10G). Sealed data are never read (sealed_guard).
# Launch, from a worktree W of the clean commit (RES = the main repo's results/):
#   systemd-run --user --slice=p1b.slice --unit=p1b-lane-<lane> -p MemoryMax=256M -p OOMScoreAdjust=800 \
#     -E W=$W -E RES=$RES /bin/bash $W/analysis/lanes/exp16_r2.sh <heavy|light>
set -u; lane=$1; cd "$W"; T=2026-11-27; X=_r2
HEAVY=6656M; LIGHT=3G
n() { echo "$RES/${T}_$1$X"; }
LOG=$(n EXP16_lane_$lane).log; HLOG=$(n EXP16_lane_heavy).log; LLOG=$(n EXP16_lane_light).log
say() { echo "=== $(date -Is) $*" >> "$LOG"; }
run() {   # run NAME CAP run.py-arguments...
  local name=$1 cap=$2; shift 2
  say "[$name, cap $cap] run.py $*"
  bash analysis/lanes/job.sh "$name$X" "$cap" "$LOG" -- .venv/bin/python run.py "$@" || say "FAILED $name"
}
REF=$(n EXP17_tune_RF-history); SUB=$(n EXP16_card_sub); SIM=$RES/2026-11-25_EXP15_nsb2p_dev/sim; IDS=$W/experiments/nsb2p/ids_dev.txt
say "lane $lane start, commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain --untracked-files=no | wc -l)"

if [ "$lane" = light ]; then
  run lucid_frag_masked $LIGHT --stages lucid_extract --out $(n EXP17_lucid_frag_masked) --args "--sim $SIM --ids $IDS --time-window 1 --packets 10 --masked --jobs 3"
  run lucid_frag_raw $LIGHT --stages lucid_extract --out $(n EXP17_lucid_frag_raw) --args "--sim $SIM --ids $IDS --time-window 1 --packets 10 --jobs 3"
  run seccdan_bif_masked $LIGHT --stages seccdan_extract --out $(n EXP17_seccdan_bif_masked) --args "--sim $SIM --ids $IDS --masked --jobs 3"
  run seccdan_bif_raw $LIGHT --stages seccdan_extract --out $(n EXP17_seccdan_bif_raw) --args "--sim $SIM --ids $IDS --jobs 3"
  run iforest_vec_masked $LIGHT --stages iforest --out $(n EXP17_iforest_vec_masked) --args "extract --variant masked --jobs 3"
  run iforest_vec_raw $LIGHT --stages iforest --out $(n EXP17_iforest_vec_raw) --args "extract --variant raw --jobs 3"
  run card_sub_bytes $LIGHT --stages card_train --out $(n EXP16_card_sub_bytes) --args "extract --mode bytes --jobs 3"
  say "light: extractions done"
  until [ -s $REF/reference_recall.csv ] || grep -q "heavy: stop" "$HLOG" 2>/dev/null; do sleep 60; done
  [ -s $REF/reference_recall.csv ] && run tune_kitsune $LIGHT --stages kitsune --out $(n EXP17_tune_kitsune) --args "tune --ref $REF --jobs 3"
  say "light: done"; exit 0
fi

[ "$lane" = heavy ] || { echo "lane: heavy | light" >&2; exit 2; }
# ---- tuning (former exp16_queue.sh and the tuning steps of queue2.sh / queue3.sh)
run card_sub $HEAVY --stages card_train --out $SUB --args "extract --mode packets --jobs 4"
run tune_RF-history $HEAVY --stages nsb2p_tabular --out $REF --args "tune --model RF-history --input nolen"
[ -s $REF/reference_recall.csv ] || { say "heavy: stop (no reference recall)"; exit 1; }
run tune_card $HEAVY --stages card_train --out $(n EXP16_tune_card) --args "tune --method card --sub $SUB --ref $REF"
run tune_count $HEAVY --stages card_train --out $(n EXP16_tune_count) --args "tune --method count --sub $SUB --ref $REF"
run tune_entropy $HEAVY --stages entropy --out $(n EXP17_tune_entropy) --args "tune --ref $REF"
for m in XGBoost LightGBM CatBoost LogReg RF; do
  run tune_$m $HEAVY --stages nsb2p_tabular --out $(n EXP17_tune_$m) --args "tune --model $m --input nolen --ref $REF"
done
run tune_transformer $HEAVY --stages nsb2p_transformer --out $(n EXP17_tune_transformer) --args "tune --ref $REF"
until grep -q "light: extractions done" "$LLOG" 2>/dev/null; do sleep 60; done
run tune_lucid $HEAVY --stages lucid --out $(n EXP17_tune_lucid) --args "tune --frag $(n EXP17_lucid_frag_masked)/frag --ref $REF"
run tune_seccdan $HEAVY --stages seccdan --out $(n EXP17_tune_seccdan) --args "tune --bif $(n EXP17_seccdan_bif_masked)/bif --ref $REF"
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
