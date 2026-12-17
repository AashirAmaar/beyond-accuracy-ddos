#!/bin/bash
# Heavy lane c (author decision 2026-11-30): the EXP16/EXP17 dev finals, decoupled from Kitsune. Replaces the tail of
# exp16_r2_heavy_b.sh, which waited for the Kitsune search (stopped; its configuration is chosen on the 15 of 19
# cached validation scenarios, 2026-11-30_EXP17_tune_kitsune_15of19). Same stages, arguments, order and 6.5 GB cap as
# heavy lane b, without the Kitsune finals (Kitsune runs in its own low-priority lane, exp17_kitsune_small.sh, and its
# scores enter a separate rehearsal folder). Tuned inputs: the gated-to-be 2026-11-27_*_r2 tune runs. Outputs:
# results/2026-11-30_EXP16_final_*. Launch from a worktree W of the commit that holds this file:
#   systemd-run --user --slice=p1b.slice --unit=p1b-lane-final-c -p MemoryMax=256M -p OOMScoreAdjust=800 \
#     -E W=$W -E RES=$RES /bin/bash $W/analysis/lanes/exp16_final_c.sh
set -u; cd "$W"
HEAVY=6656M
t() { echo "$RES/2026-11-27_$1_r2"; }          # tune and extraction runs of r2
n() { echo "$RES/2026-11-30_$1"; }             # outputs of this lane
LOG=$(n EXP16_lane_final_c).log
say() { echo "=== $(date -Is) $*" >> "$LOG"; }
run() {   # run NAME CAP run.py-arguments...
  local name=$1 cap=$2; shift 2
  say "[$name, cap $cap] run.py $*"
  bash analysis/lanes/job.sh "$name" "$cap" "$LOG" -- .venv/bin/python run.py "$@" || say "FAILED $name"
}
REF=$(t EXP17_tune_RF-history); SUB=$(t EXP16_card_sub); KIT=$(n EXP17_tune_kitsune_15of19)
say "final lane c start, commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain --untracked-files=no | wc -l)"
[ -s $KIT/Kitsune_masked/selection.json ] || { say "final c: stop (no Kitsune selection)"; exit 1; }

TUNED="$REF $(t EXP16_tune_card) $(t EXP16_tune_count) $(t EXP17_tune_entropy) $(t EXP17_tune_transformer)"
for m in XGBoost LightGBM CatBoost LogReg RF; do TUNED="$TUNED $(t EXP17_tune_$m)"; done
TUNED="$TUNED $(t EXP17_tune_lucid) $(t EXP17_tune_seccdan) $KIT $(t EXP17_tune_iforest)"
run final_selection $HEAVY --stages nsb2p_selection --out $(n EXP16_final_selection) --args "--tuned $TUNED"
[ $(($(wc -l < $(n EXP16_final_selection)/selection.csv))) -eq 15 ] || { say "final c: stop (selection.csv does not hold 14 methods)"; exit 1; }
SC=""
fin() { local slug=$1; shift; SC="$SC $(n EXP16_final_$slug)"; run final_$slug $HEAVY "$@" --out $(n EXP16_final_$slug); }
fin card --stages card_train --args "final --method card --sub $SUB --tuned $(t EXP16_tune_card)"
fin card_nopop --stages card_train --args "final --method card_nopop --sub $SUB --tuned $(t EXP16_tune_card)"
fin count_frozen --stages card_train --args "final --method count_frozen --sub $SUB"
fin count --stages card_train --args "final --method count --sub $SUB --tuned $(t EXP16_tune_count)"
fin card_bytes --stages card_train --args "final --method card --mode bytes --sub $(t EXP16_card_sub_bytes) --tuned $(t EXP16_tune_card)"
fin RF-history --stages nsb2p_tabular --args "final --model RF-history --input nolen --tuned $REF"
fin transformer --stages nsb2p_transformer --args "final --tuned $(t EXP17_tune_transformer)"
for m in XGBoost LightGBM CatBoost LogReg RF; do for i in nolen raw; do
  fin ${m}_$i --stages nsb2p_tabular --args "final --model $m --input $i --tuned $(t EXP17_tune_$m)"; done; done
fin entropy --stages entropy --args "final --tuned $(t EXP17_tune_entropy)"
for i in masked raw; do
  fin lucid_$i --stages lucid --args "final --frag $(t EXP17_lucid_frag_$i)/frag --tuned $(t EXP17_tune_lucid) --name LUCID_$i"
  fin seccdan_$i --stages seccdan --args "final --bif $(t EXP17_seccdan_bif_$i)/bif --tuned $(t EXP17_tune_seccdan) --name SecCDAN_$i"
  fin iforest_$i --stages iforest --args "final --vec $(t EXP17_iforest_vec_$i)/vec --tuned $(t EXP17_tune_iforest) --name iForest_$i"
done
echo "$SC" > $(n EXP16_final_c_scores.txt)
run final_criteria_rehearsal $HEAVY --stages nsb2p_criteria --out $(n EXP16_final_criteria_rehearsal) --args "--eval-role test --scores$SC"
say "final c: rehearsal done"
for s in 42 123 456 789 1024; do
  run final_card_audit_test_$s $HEAVY --stages card_audit --out $(n EXP16_final_card_audit_test_$s) --args "--feat-train $RES/2026-11-25_EXP15_nsb2p_dev_features --feat-eval $RES/2026-11-25_EXP15_nsb2p_dev_features --scenarios-eval $W/experiments/nsb2p/scenarios_dev.csv --seed $s --eval-role test --jobs 4"
done
say "final c: done"
