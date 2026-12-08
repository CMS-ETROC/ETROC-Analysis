#!/bin/bash
# depth_gate.sh <campaign> <run> [prio]      environment: DG_B = driver directory (bias_scans_macN)
# 2026-11-12. Called by chain_c9.sh before step 9. With step 9 on the pool there is no step-9 lane any more, so
# without a gate every waiting chain would start at once and every run would finish late. A run passes only when
#   1. it holds the first ticket of the driver's queue ($DG_B/dq; tickets sort by prio, campaign, run number, so
#      prio 0 goes before prio 1 and runs go in run order), and
#   2. fewer than DEPTH other full-statistics runs of the driver are in flight: state/<run>.s9.start or .s9.done
#      exists, .s13.done does not, and a chain process of that run is alive (chain.sh, chain_c9.sh, chain_c10.sh or chain_c11.sh; c10 added 2026-11-24, c11 2026-11-30).
# DEPTH is the integer in $DG_B/depth9 (default 3), re-read at every poll:
#   echo N > depth9.new && mv depth9.new depth9
# Passing writes state/<run>.s9.start under the lock. A run that already has that file returns at once (restart of a
# chain). Tickets whose chain is gone are dropped. Prints one line when it starts to wait and one when it passes.
# Test hooks: DG_OWNER (pid that owns the ticket, default the calling chain), DG_ALIVE (command used instead of the
# process check; called with <campaign> <run>), DG_POLL (seconds between polls).
set -uo pipefail
camp=$1; run=$2; prio=${3:-0}
B=${DG_B:?DG_B (driver directory) is not set}
ST=$B/chain/$camp/state/$run
ts() { date '+%F %T'; }
[ -e $ST.s9.start ] && exit 0
Q=$B/dq; mkdir -p $Q
num=$(echo "$run" | tr -cd '0-9'); num=$((10#${num:-0}))
me=$(printf '%s_%s_%06d_%s' "$prio" "$camp" "$num" "$run")
echo ${DG_OWNER:-$PPID} > $Q/$me
trap 'rm -f $Q/$me' EXIT
alive() {
  if [ -n "${DG_ALIVE:-}" ]; then $DG_ALIVE "$1" "$2"; return; fi
  pgrep -u $(id -u) -f "${B##*/}/chain(_c9|_c10|_c11)?\.sh ($1 )?$2( |\$)" > /dev/null 2>&1
}
exec 8>$B/depth9.lock
note=0
while true; do
  flock -x 8
  d=$(cat $B/depth9 2>/dev/null || true); case "$d" in ""|*[!0-9]*) d=3 ;; esac
  first=""
  for t in $(ls $Q 2>/dev/null | sort); do
    p=$(cat $Q/$t 2>/dev/null || true)
    if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then first=$t; break; fi
    rm -f $Q/$t
  done
  n=0; seen=" "
  for f in $B/chain/*/state/run*.s9.start $B/chain/*/state/run*.s9.done; do
    [ -e "$f" ] || continue
    r=${f##*/}; r=${r%.s9.*}; c=${f%/state/*}; c=${c##*/}
    case $r in *_sub*) continue ;; esac
    case "$seen" in *" $c/$r "*) continue ;; esac
    seen="$seen$c/$r "
    if [ -e $B/chain/$c/state/$r.s13.done ]; then continue; fi
    if [ "$c" = "$camp" ] && [ "$r" = "$run" ]; then continue; fi
    if alive "$c" "$r"; then n=$((n + 1)); fi
  done
  if [ "$first" = "$me" ] && [ $n -lt $d ]; then
    date '+%F %T' > $ST.s9.start
    rm -f $Q/$me
    flock -u 8
    break
  fi
  flock -u 8
  if [ $note -eq 0 ]; then
    echo "[$(ts)] $camp $run step9 waits at the depth gate: $n other run(s) in flight, depth $d, first in the queue ${first:-none}"
    note=1
  fi
  sleep ${DG_POLL:-$((75 + RANDOM % 45))}
done
echo "[$(ts)] $camp $run passes the depth gate ($n other run(s) in flight, depth $d)"
