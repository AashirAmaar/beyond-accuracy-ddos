#!/bin/bash
# EXP19 heavy lane (plan experiments/EXP19_final_sealed.md; author request 2026-12-01). MODE=mock: dev validation
# scenarios as the evaluation set, split seed 42, NSB_FINAL_RUN must be unset (§4). MODE=sealed: the single final run,
# NSB_FINAL_RUN = sha256 of CRITERIA.md. One heavy job at a time (cap 6656M); the Kitsune lane (exp19_kitsune.sh)
# runs beside it (cap 3G). Launch from a worktree W of the commit that holds this file:
#   systemd-run --user --slice=p1b.slice --unit=p1b-lane-x19<m|s> -p MemoryMax=256M -p OOMScoreAdjust=800 \
#     -E W=$W -E RES=$RES -E MODE=mock|sealed -E D=<date> [-E NSB_FINAL_RUN=<sha>] /bin/bash $W/analysis/lanes/exp19.sh
set -u; cd "$W"
HEAVY=6656M
KEY=$(sha256sum experiments/nsb2p/CRITERIA.md | cut -c1-64)
DEVSIM=$RES/2026-11-25_EXP15_nsb2p_dev/sim; DEVF=$RES/2026-11-25_EXP15_nsb2p_dev_features
B=$RES/2026-12-01_EXP16b_card_v2; t() { echo "$RES/2026-11-27_$1_r2"; }
REG=$RES/2026-12-01_EXP19_dev_regen                 # dev caches regenerated at this commit (shared by mock and sealed)
if [ "$MODE" = sealed ]; then
  P=$RES/${D}_EXP19_; SIM_E=$RES/2026-11-26_EXP15_nsb2p_sealed/sim; TABLE=$W/experiments/nsb2p/scenarios_sealed.csv
  ROLE=test; SEEDS=""; KIT_E=$W/experiments/nsb2p/kitsune_subset_sealed_small.csv; X=x19s
  [ "${NSB_FINAL_RUN:-}" = "$KEY" ] || { echo "sealed mode needs NSB_FINAL_RUN = $KEY" >&2; exit 1; }
else
  P=$RES/${D}_EXP19_mock_; SIM_E=$DEVSIM; TABLE=$W/experiments/nsb2p/scenarios_dev.csv
  ROLE=val; SEEDS=42; KIT_E=$W/experiments/nsb2p/exp19_mock_kitsune.csv; X=x19m
  [ -z "${NSB_FINAL_RUN:-}" ] || { echo "mock mode runs without NSB_FINAL_RUN" >&2; exit 1; }
fi
LOG=${P}lane.log; IN=${P}inputs; mkdir -p $IN
say() { echo "=== $(date -Is) $*" >> "$LOG"; }
fail() { say "FAILED $*"; exit 1; }
job() { local name=$1 cap=$2; shift 2; say "[$name, cap $cap] $*"
        bash analysis/lanes/job.sh "${X}_$name" "$cap" "$LOG" -- env NSB_FINAL_RUN="${NSB_FINAL_RUN:-}" "$@" || fail "$name"; }
run() { local name=$1 cap=$2; shift 2; job "$name" "$cap" .venv/bin/python run.py "$@"; }
say "EXP19 lane start, MODE=$MODE, commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain --untracked-files=no | wc -l), key $KEY"
EV="--eval-units ${P}units/units.parquet --eval-feat ${P}features --eval-role $ROLE --eval-name sealed ${SEEDS:+--seeds $SEEDS}"

# ---- 1. scenario lists (tables only)
.venv/bin/python - "$MODE" "$TABLE" "$IN" "$W" <<'EOF' || fail ids
import sys, pandas as pd; sys.path.insert(0, sys.argv[4] + "/analysis"); import nsb2p_common as N
mode, table, out = sys.argv[1:4]
t = pd.read_csv(table)
if mode == "sealed":
    sp = N.load_splits(); test = set(sp[sp.role == "test"].group)
    S = sorted(t[t.scenario_id.map(N.group_key).isin(test)].scenario_id)
    h = t.nTcp + t.nAttackers + t.nVoip + t.nVideo; cand = sorted(t[h == h.max()].scenario_id)
else:
    S = sorted(l.strip() for l in open(sys.argv[4] + "/experiments/nsb2p/exp19_mock_ids.txt") if l.strip()); cand = S
for n, ids in (("ids_eval", S), ("ids_c4cand", cand), ("ids_feat", sorted(set(S) | set(cand)))):
    open(f"{out}/{n}.txt", "w").write("\n".join(ids) + "\n")
print(len(S), "evaluation scenarios,", len(cand), "C4 candidates")
EOF
say "ids: $(wc -l < $IN/ids_eval.txt) evaluation scenarios, $(wc -l < $IN/ids_c4cand.txt) C4 candidates"

# ---- 2. evaluation inputs
run features $HEAVY --stages capture_features --out ${P}features --args "--sim $SIM_E --ids $IN/ids_feat.txt --jobs 6"
run units 4G --stages nsb2p_split --out ${P}units --args "--scenarios $TABLE --feat ${P}features --ids $IN/ids_eval.txt --check-splits --jobs 6"
run c4pick 2G --stages exp19_inputs --out ${P}c4 --args "c4pick --feat ${P}features --ids $IN/ids_c4cand.txt"
sort -u $IN/ids_eval.txt ${P}c4/c4_id.txt > $IN/ids_v2.txt
run v2_elem $HEAVY --stages card_v2 --out ${P}v2_elem --args "extract_eval --feat ${P}features --ids $IN/ids_v2.txt --jobs 4"
for i in raw masked; do m=""; [ $i = masked ] && m="--masked"
  run lucid_frag_$i 4G --stages lucid_extract --out ${P}lucid_frag_$i --args "--sim $SIM_E --ids $IN/ids_eval.txt --time-window 1 --packets 10 $m --jobs 3"
  run seccdan_bif_$i 4G --stages seccdan_extract --out ${P}seccdan_bif_$i --args "--sim $SIM_E --ids $IN/ids_eval.txt $m --jobs 3"
done
run iforest_vec_masked 4G --stages iforest --out ${P}iforest_vec_masked --args "extract --variant masked --sim $SIM_E --ids $IN/ids_eval.txt --jobs 2"

# ---- 3. dev caches deleted on 2026-12-01 (regenerated here, checked against their content manifests)
for i in raw masked; do m=""; [ $i = masked ] && m="--masked"
  if [ ! -e ${REG}_lucid_frag_$i/VERIFIED ]; then
    run reg_lucid_$i 4G --stages lucid_extract --out ${REG}_lucid_frag_$i --args "--sim $DEVSIM --ids $W/experiments/nsb2p/ids_dev.txt --time-window 1 --packets 10 $m --jobs 3"
    job reg_lucid_${i}_verify 2G .venv/bin/python analysis/content_manifest.py verify $RES/2026-11-27_EXP17_lucid_frag_${i}_r2/frag_CONTENT_SHA256.tsv ${REG}_lucid_frag_$i/frag
    date -Is > ${REG}_lucid_frag_$i/VERIFIED
  fi
done
if [ ! -e ${REG}_iforest_vec_masked/VERIFIED ]; then
  run reg_iforest 4G --stages iforest --out ${REG}_iforest_vec_masked --args "extract --variant masked --sim $DEVSIM --jobs 2"
  job reg_iforest_verify 2G .venv/bin/python analysis/content_manifest.py verify $RES/2026-11-27_EXP17_iforest_vec_masked_r2/vec_CONTENT_SHA256.tsv ${REG}_iforest_vec_masked/vec
  date -Is > ${REG}_iforest_vec_masked/VERIFIED
fi

# ---- 4. one folder per input with dev + evaluation files
L() { job link_$1 2G .venv/bin/python analysis/exp19_inputs.py link --dev $2 --eval $3 --glob "$4" --ids $IN/${6:-ids_eval}.txt --out ${P}in/$1 ${5:+--sub $5}; }
L lucid_raw ${REG}_lucid_frag_raw/frag ${P}lucid_frag_raw/frag '*.npz'
L lucid_masked ${REG}_lucid_frag_masked/frag ${P}lucid_frag_masked/frag '*.npz'
L bif_raw $(t EXP17_seccdan_bif_raw)/bif ${P}seccdan_bif_raw/bif '*.parquet'
L bif_masked $(t EXP17_seccdan_bif_masked)/bif ${P}seccdan_bif_masked/bif '*.parquet'
L vec_masked ${REG}_iforest_vec_masked/vec ${P}iforest_vec_masked/vec '*.npz'
L v2/elem ${B}_extract/elem ${P}v2_elem/elem '*.parquet' ${B}_extract/sub.parquet ids_v2
L sim $DEVSIM $SIM_E '*'
say "inputs linked"

# ---- 5. finals (fit on dev training groups; scored on dev validation units and on the evaluation units)
SC=""
fin() { local slug=$1; shift; SC="$SC ${P}final_$slug"; run final_$slug $HEAVY --out ${P}final_$slug "$@"; }
V2A="--elem ${P}in/v2 --audit ${B}_audit --tuned ${B}_tune"
fin card_v2_calib_none --stages card_v2 --args "final $V2A --groups RF+HS+RESP+COH --calib none --name card_v2_calib_none $EV"
fin card_v2 --stages card_v2 --args "final $V2A --groups RF+HS+RESP+COH --calib protocol --name card_v2 $EV"
fin v2n_nopop --stages card_v2 --args "final $V2A --groups RF+HS+RESP+COHnp --calib none --name v2n_nopop $EV"
fin v2n_nowin --stages card_v2 --args "final $V2A --groups RF+HS+RESP+COHc --calib none --name v2n_nowin $EV"
fin v2n_noC --stages card_v2 --args "final $V2A --groups RF+HS+RESPnc+COH --calib none --name v2n_noC $EV"
fin v2n_RF --stages card_v2 --args "final $V2A --groups RF --calib none --name v2n_RF $EV"
fin RF-history --stages nsb2p_tabular --args "final --model RF-history --input nolen --tuned $(t EXP17_tune_RF-history) $EV"
fin transformer --stages nsb2p_transformer --args "final --tuned $(t EXP17_tune_transformer) $EV"
fin count_frozen --stages card_train --args "final --method count_frozen --sub $(t EXP16_card_sub) $EV"
fin count --stages card_train --args "final --method count --sub $(t EXP16_card_sub) --tuned $(t EXP16_tune_count) $EV"
for m in RF XGBoost LightGBM CatBoost LogReg; do
  fin ${m}_nolen --stages nsb2p_tabular --args "final --model $m --input nolen --tuned $(t EXP17_tune_$m) $EV"; done
fin entropy --stages entropy --args "final --tuned $(t EXP17_tune_entropy) $EV"
fin iforest_masked --stages iforest --args "final --vec ${P}in/vec_masked --tuned $(t EXP17_tune_iforest) --name iForest_masked $EV"
[ "$MODE" = sealed ] && { rm -rf ${REG}_iforest_vec_masked/vec; say "deleted the regenerated dev iForest vectors (manifest-checked; DELETED_CACHE.md of the r2 run)"; }
for i in masked raw; do
  fin lucid_$i --stages lucid --args "final --frag ${P}in/lucid_$i --tuned $(t EXP17_tune_lucid) --name LUCID_$i $EV"
  fin seccdan_$i --stages seccdan --args "final --bif ${P}in/bif_$i --tuned $(t EXP17_tune_seccdan) --name SecCDAN_$i $EV"
done
AE=$(cat $W/experiments/nsb2p/exp19_seccdan_adapt.txt 2>/dev/null | grep -o 'adapt_epochs=[0-9]*' | cut -d= -f2); AE=${AE:-100}
ADAPT_INPUTS=$(grep -o 'inputs=[a-z,]*' $W/experiments/nsb2p/exp19_seccdan_adapt.txt 2>/dev/null | cut -d= -f2 | tr ',' ' '); ADAPT_INPUTS=${ADAPT_INPUTS:-masked}
for i in $ADAPT_INPUTS; do
  fin seccdan_adapt_$i --stages seccdan --args "final --bif ${P}in/bif_$i --tuned $(t EXP17_tune_seccdan) --name SecCDAN_adapt_$i --adapt-epochs $AE $EV"
done
echo "$SC" > ${P}final_scores.txt
say "finals done"

# ---- 6. C5 audit of CARD v2 on the evaluation flow-windows
run audit_v2 $HEAVY --stages card_v2 --out ${P}audit_v2 --args "audit_eval --elem ${P}in/v2 --sub ${B}_extract --eval-units ${P}units/units.parquet --eval-role $ROLE ${SEEDS:+--seeds $SEEDS}"

# ---- 7. wait for the Kitsune lane, then C4 on a quiet machine
# the Kitsune lane's own fatal lines only ("=== <date> FAILED ..."); a Kitsune_raw unit failure is reported, not fatal (§1.4)
until grep -q "kitsune lane: done" ${P}kitsune_lane.log 2>/dev/null; do grep -qE "^=== [0-9]{4}-[0-9T:+-]+ FAILED" ${P}kitsune_lane.log 2>/dev/null && fail "kitsune lane"; sleep 120; done
while [ $(systemctl --user list-units --state=active --no-legend 'p1b-*' | grep -v "p1b-lane-x19" | wc -l) -gt 0 ]; do sleep 60; done
# quiet machine (C4): wait until the 1-min load average is below 1.0, at most 30 min; log the busiest processes
Q0=$(date +%s); while awk '{exit !($1 >= 1.0)}' /proc/loadavg && [ $(( $(date +%s) - Q0 )) -lt 1800 ]; do sleep 30; done
say "C4: quiet (no other p1b unit; waited $(( $(date +%s) - Q0 )) s); loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
ps -eo pcpu,rss,comm --sort=-pcpu | head -6 | sed 's/^/    /' >> "$LOG"
NICE=0 job timing $HEAVY env OMP_NUM_THREADS=1 .venv/bin/python run.py --stages card_v2_online --out ${P}timing \
  --args "--feat ${P}features --sid $(cat ${P}c4/c4_id.txt) --elem ${B}_extract --audit ${B}_audit --tuned ${B}_tune --check-elem ${P}v2_elem"
NICE=0 job throughput 4G .venv/bin/python run.py --stages exp19_inputs --out ${P}throughput \
  --args "throughput --sim $DEVSIM --sid nsb2p_dev_fqcodel_main_syn_tcp20_att100_100pps_bursty_bghigh_seed1"

# ---- 8. completeness gate (no metric), then the report stage (once)
KF="${P}final_Kitsune_masked"; [ -e ${P}final_Kitsune_raw/KITSUNE_RAW_DONE ] && KF="$KF ${P}final_Kitsune_raw"
ALL="$SC $KF"
run gate 4G --stages exp19_gate --out ${P}gate --args "--scores $ALL --eval-units ${P}units/units.parquet --eval-role $ROLE --eval-name sealed ${SEEDS:+--seeds $SEEDS} --kitsune-dev-subset $W/experiments/nsb2p/kitsune_subset_dev_small.csv --kitsune-eval-subset $KIT_E $([ $MODE = mock ] && echo --mock-compare)"
say "gate passed; report stage"
run criteria 4G --stages nsb2p_criteria --out ${P}criteria --args "--scores $ALL --eval-units ${P}units/units.parquet --eval-role $ROLE --eval-name sealed --card card_v2_calib_none ${SEEDS:+--seeds $SEEDS}"
run report 6G --stages exp19_report --out ${P}report --args "--scores $ALL --eval-units ${P}units/units.parquet --eval-role $ROLE --eval-name sealed --criteria ${P}criteria --audit ${P}audit_v2 --timing ${P}timing --kitsune-pair $RES/2026-12-01_EXP17_masked_sanity_kitsune ${SEEDS:+--seeds $SEEDS}"
say "EXP19 lane: done"
