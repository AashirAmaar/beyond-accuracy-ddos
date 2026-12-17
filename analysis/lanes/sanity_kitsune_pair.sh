#!/bin/bash
# Masked-baseline sanity check, Kitsune part (author request 2026-12-01): official Kitsune (max AE 10) on the raw and
# the masked gateway TSV of two small low-load scenarios of the Kitsune subset, then nsb2p_sanity --kitsune-pair.
# Launch from a worktree W of the commit that holds this file:
#   systemd-run --user --slice=p1b.slice --unit=p1b-lane-kitpair -p MemoryMax=256M -p OOMScoreAdjust=800 \
#     -E W=$W -E RES=$RES /bin/bash $W/analysis/lanes/sanity_kitsune_pair.sh
set -u; cd "$W"
OUT=$RES/2026-12-01_EXP17_masked_sanity_kitsune; K=$OUT/kitsune; LOG=$OUT.log
SIM=$RES/2026-11-25_EXP15_nsb2p_dev/sim
mkdir -p $K
printf "%s\n" nsb2p_dev_fqcodel_lowload_syn_tcp5_att10_tot10pps_bursty_bglow_seed2 \
  nsb2p_dev_fqcodel_lowload_udp_tcp5_att10_150Kbps_pkt1024_bursty_bghigh_seed2 > $K/ids.txt
say() { echo "=== $(date -Is) $*" >> "$LOG"; }
say "kitsune pair start, commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain --untracked-files=no | wc -l)"
bash analysis/lanes/job.sh kitpair_tsv_raw 2G $LOG -- .venv/bin/python analysis/baselines/kitsune_adapter.py --sim $SIM --ids $K/ids.txt --out $K &
bash analysis/lanes/job.sh kitpair_tsv_masked 2G $LOG -- .venv/bin/python analysis/baselines/kitsune_adapter.py --sim $SIM --ids $K/ids.txt --out $K --masked &
wait
for t in $K/*_gateway.tsv $K/*_gateway_masked.tsv; do
  b=$(basename $t .tsv)
  bash analysis/lanes/job.sh kitpair_$b 1500M $LOG -- external/kitsune/.venv/bin/python analysis/baselines/kitsune_run.py $t $K/$b --max-ae 10 &
done
wait
bash analysis/lanes/job.sh kitpair_analysis 2G $LOG -- .venv/bin/python run.py --stages nsb2p_sanity --out $OUT --args "--kitsune-pair $K"
rm -f $K/*.tsv     # the TSVs are regenerable (kitsune_adapter.py); the RMSE files stay
say "kitsune pair done"
