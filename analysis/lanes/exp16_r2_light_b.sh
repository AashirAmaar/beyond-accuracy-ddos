#!/bin/bash
# Replacement for the light lane of exp16_r2.sh (2026-11-27 16:3x). The iForest extraction (masked, --jobs 3) was
# killed at its 3 GB cap at 128/1440 scenarios (memcg OOM, contained to its unit; worker anon ~1.2 GB each), and the
# raw one ran at ~2.4 GB anon. Same steps, same stage code (worktree W at f735837), same output folders and the same
# lane log (the heavy lane waits on "light: extractions done" / "light: done" there), with fewer workers. The worker
# count does not change any output: every scenario is processed independently and joblib returns results in order.
# A step that fails is retried once with --jobs 1; the failed attempt's folder is moved to <folder>_killed<k> and
# marked not citable, so every output folder holds a single complete launch. Launch:
#   systemd-run --user --slice=p1b.slice --unit=p1b-lane-light-b -p MemoryMax=256M -p OOMScoreAdjust=800 \
#     -E W=$W -E RES=$RES /bin/bash <this file>
set -u; cd "$W"; T=2026-11-27; X=_r2; LIGHT=3G
n() { echo "$RES/${T}_$1$X"; }
LOG=$(n EXP16_lane_light).log
say() { echo "=== $(date -Is) $*" >> "$LOG"; }
aside() {   # aside DIR REASON: move a failed attempt out of the way, marked not citable
  local d=$1 k=1; [ -e "$d" ] || return 0
  while [ -e "${d}_killed$k" ]; do k=$((k+1)); done
  mv "$d" "${d}_killed$k"
  printf '# Interrupted, not citable\n\n%s\nReplaced by a complete launch in %s (analysis/lanes/exp16_r2_light_b.sh).\n' "$2" "$(basename "$d")" > "${d}_killed$k/INTERRUPTED.md"
  say "moved failed attempt to $(basename "${d}_killed$k")"
}
step() {    # step NAME OUT JOBS1 run.py-arguments-with-@JOBS@ : first try JOBS1 workers, then 1
  local name=$1 out=$2 j=$3 a; shift 3
  for try in 1 2; do
    a=${*//@JOBS@/$j}
    say "[$name, cap $LIGHT, try $try] run.py ${a% --args *} --out $out --args ${a#* --args }"
    if bash analysis/lanes/job.sh "${name}${X}_b$try" "$LIGHT" "$LOG" -- .venv/bin/python run.py ${a% --args *} --out "$out" --args "${a#* --args }"; then return 0; fi
    say "FAILED-RETRY $name (try $try, --jobs $j)"
    aside "$out" "Attempt $try of $name (--jobs $j) failed (killed at its $LIGHT memory cap or error); see $(basename "$LOG")."
    j=1
  done
  say "FAILED $name"; return 1
}
say "light lane b start (replaces p1b-lane-light), commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain --untracked-files=no | wc -l)"
while systemctl --user is-active -q p1b-iforest_vec_raw_r2; do sleep 30; done
aside "$(n EXP17_iforest_vec_masked)" "Killed at its 3G memory cap at 16:29:29 (memcg OOM, --jobs 3), 128 of 1440 scenarios written."
grep -q "=== unit p1b-iforest_vec_raw_r2: exit 0" "$LOG" || aside "$(n EXP17_iforest_vec_raw)" "Killed at its 3G memory cap or failed (--jobs 3); see $(basename "$LOG")."
for v in masked raw; do
  [ -d "$(n EXP17_iforest_vec_$v)" ] || step iforest_vec_$v "$(n EXP17_iforest_vec_$v)" 2 --stages iforest --args "extract --variant $v --jobs @JOBS@"
done
step card_sub_bytes "$(n EXP16_card_sub_bytes)" 2 --stages card_train --args "extract --mode bytes --jobs @JOBS@"
say "light: extractions done"
REF=$(n EXP17_tune_RF-history)
[ -s $REF/reference_recall.csv ] && step tune_kitsune "$(n EXP17_tune_kitsune)" 2 --stages kitsune --args "tune --ref $REF --jobs @JOBS@"
say "light: done"
