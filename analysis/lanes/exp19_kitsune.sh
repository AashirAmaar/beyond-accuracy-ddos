#!/bin/bash
# EXP19 Kitsune lane (plan experiments/EXP19_final_sealed.md §1.2, §1.4), beside the heavy lane exp19.sh; waits for
# its "inputs linked". Kitsune_masked: the dev validation elements of 2026-11-30_EXP17_final_kitsune_masked_small are
# copied (sha256 list kept), the evaluation subset is computed. Kitsune_raw: dev validation and evaluation elements
# computed here (mock: the dev raw elements it computes are reused by the sealed run, copied with checksums).
# Launch (same W, RES, MODE, D, NSB_FINAL_RUN as the heavy lane):
#   systemd-run --user --slice=p1b.slice --unit=p1b-lane-x19k<m|s> -p MemoryMax=256M -p OOMScoreAdjust=800 \
#     -E W=$W -E RES=$RES -E MODE=mock|sealed -E D=<date> [-E NSB_FINAL_RUN=<sha>] /bin/bash $W/analysis/lanes/exp19_kitsune.sh
set -u; cd "$W"
KEY=$(sha256sum experiments/nsb2p/CRITERIA.md | cut -c1-64)
if [ "$MODE" = sealed ]; then
  P=$RES/${D}_EXP19_; ROLE=test; SEEDS=""; KIT_E=$W/experiments/nsb2p/kitsune_subset_sealed_small.csv; X=x19s
  [ "${NSB_FINAL_RUN:-}" = "$KEY" ] || exit 1
else
  P=$RES/${D}_EXP19_mock_; ROLE=val; SEEDS=42; KIT_E=$W/experiments/nsb2p/exp19_mock_kitsune.csv; X=x19m
  [ -z "${NSB_FINAL_RUN:-}" ] || exit 1
fi
LOG=${P}kitsune_lane.log; START=$(date +%s)
say() { echo "=== $(date -Is) $*" >> "$LOG"; }
say "kitsune lane start, MODE=$MODE, commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain --untracked-files=no | wc -l)"
until grep -q "inputs linked" ${P}lane.log 2>/dev/null; do grep -q "FAILED" ${P}lane.log 2>/dev/null && { say "FAILED (heavy lane failed before inputs)"; exit 1; }; sleep 120; done
EV="--eval-units ${P}units/units.parquet --eval-feat ${P}features --eval-role $ROLE --eval-name sealed ${SEEDS:+--seeds $SEEDS}"
KA="--tuned $RES/2026-11-30_EXP17_tune_kitsune_15of19 --subset $W/experiments/nsb2p/kitsune_subset_dev_small.csv --sim ${P}in/sim --eval-subset $KIT_E --jobs 3"
copy() {   # copy cached dev elements (*__m10.npz) of $1 into $2 with a sha256 list
  mkdir -p $2; ( cd $1 && sha256sum *__m10.npz ) > $2/../../elements_copied.sha256 && cp -n $1/*__m10.npz $2/ && ( cd $2 && sha256sum -c --quiet ../../elements_copied.sha256 ) ; }
copy $RES/2026-11-30_EXP17_final_kitsune_masked_small/elements/masked ${P}final_Kitsune_masked/elements/masked || { say "FAILED copy masked"; exit 1; }
say "[Kitsune_masked] copied $(ls ${P}final_Kitsune_masked/elements/masked | wc -l) dev elements"
NICE=19 bash analysis/lanes/job.sh ${X}_kitsune_masked 3G "$LOG" -- env NSB_FINAL_RUN="${NSB_FINAL_RUN:-}" .venv/bin/python run.py --stages kitsune \
  --out ${P}final_Kitsune_masked --args "final --name Kitsune_masked $KA $EV" || { say "FAILED kitsune_masked"; exit 1; }
MR=$RES/2026-12-01_EXP19_mock_final_Kitsune_raw/elements/raw
[ "$MODE" = sealed ] && [ -d $MR ] && { copy $MR ${P}final_Kitsune_raw/elements/raw && say "[Kitsune_raw] copied $(ls $MR | wc -l) dev elements of the mock"; }
NICE=19 MAXSEC=$((START + 259200 - $(date +%s))) bash analysis/lanes/job.sh ${X}_kitsune_raw 3G "$LOG" -- env NSB_FINAL_RUN="${NSB_FINAL_RUN:-}" .venv/bin/python run.py --stages kitsune \
  --out ${P}final_Kitsune_raw --args "final --name Kitsune_raw $KA $EV" && date -Is > ${P}final_Kitsune_raw/KITSUNE_RAW_DONE || say "Kitsune_raw not complete (reported per plan §1.4)"
say "kitsune lane: done"
