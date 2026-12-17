#!/bin/bash
# job.sh NAME MEMMAX LOG -- CMD...      (runs CMD in the current directory)
# One long job = one transient systemd user unit (AGENTS.md section 9, rule of 2026-11-27): inside p1b.slice (all jobs
# together <= 10 GB), its own MemoryMax, no swap, OOMScoreAdjust 800 (on any OOM the kernel kills the job before the
# desktop, the terminal or Claude Code), nice 10 (or $NICE, e.g. 19 for a low-priority lane); $MAXSEC sets a hard run-time limit (RuntimeMaxSec); $OOMPOLICY=continue keeps the unit alive when the kernel kills one of its processes at the cap (EXP18 extract: the parent sees the kill and splits the piece). Blocks until the job ends and returns its exit status. Appends the
# job's output and one summary line to LOG: exit status and the unit's cgroup memory.peak (anon + page cache, so an
# upper bound of the job's own memory).
set -u
[ $# -ge 5 ] && [ "$4" = "--" ] || { echo "usage: job.sh NAME MEMMAX LOG -- CMD..." >&2; exit 2; }
name=$1; mem=$2; log=$3; shift 4
unit="p1b-${name//[^A-Za-z0-9_.-]/_}"
systemd-run --user --slice=p1b.slice --unit="$unit" --collect --wait --quiet \
  -p MemoryMax="$mem" -p MemorySwapMax=0 -p OOMScoreAdjust=800 -p Nice="${NICE:-10}" ${MAXSEC:+-p RuntimeMaxSec=$MAXSEC} ${OOMPOLICY:+-p OOMPolicy=$OOMPOLICY} \
  -p WorkingDirectory="$PWD" -p StandardOutput=append:"$log" -p StandardError=append:"$log" \
  /bin/bash -c 'cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup); "$@"; rc=$?
    echo "=== unit '"$unit"': exit $rc, memory.peak $(( $(cat $cg/memory.peak) >> 20 )) MiB (cap '"$mem"')"; exit $rc' job "$@"
rc=$?
[ $rc -eq 0 ] || echo "=== unit $unit: FAILED (systemd-run exit $rc; a kill at the memory cap shows as exit 137 or no exit line)" >> "$log"
exit $rc
