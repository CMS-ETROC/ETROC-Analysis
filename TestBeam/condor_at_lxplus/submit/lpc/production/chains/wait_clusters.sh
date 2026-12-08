#!/bin/bash
# Wait until every listed cluster has a terminate/abort event for all its jobs (from the job
# event logs recorded by gate_submit.sh), then print per cluster: jobs, exit-0 count, others.
# Returns 1 if any job did not end with return value 0.
# 2026-11-24: returns 2 at once when no cluster is given or a cluster has no gate record (both used to return 0, which
# let a chain go on as if its jobs had ended). A record moves from active/ to done/ once; it is read from active/ first,
# then from done/, so a move between the two reads is not mistaken for a missing record.
# usage: wait_clusters.sh <cluster> [...]
G=/uscms_data/d3/murtazas/bias_scans_mac3/gate
readrec() {  # readrec <cluster>: sets cid k n log from its gate record; returns 1 if there is none
  local f
  for f in $G/active/$1 $G/done/$1; do
    cid=""; k=""; n=""; log=""
    read cid k n log 2>/dev/null < $f
    [ "$cid" = "$1" ] && [ -n "$log" ] && [[ $n =~ ^[0-9]+$ ]] && return 0
  done
  return 1
}
[ $# -gt 0 ] || { echo "wait_clusters.sh: no cluster given"; exit 2; }
for c in "$@"; do readrec $c || { echo "wait_clusters.sh: no gate record for cluster $c"; exit 2; }; done
while true; do
  left=0
  for c in "$@"; do
    readrec $c || { echo "wait_clusters.sh: the gate record of cluster $c disappeared"; exit 2; }
    d=$(grep -c "^00[59] ($cid\." "$log" 2>/dev/null || true)
    [ $d -lt $n ] && left=$((left + n - d))
  done
  [ $left -eq 0 ] && break
  sleep 120
done
bad=0
for c in "$@"; do
  readrec $c || { echo "wait_clusters.sh: the gate record of cluster $c disappeared"; exit 2; }
  ok=$(grep -A2 "^005 ($cid\." "$log" | grep -c "return value 0)" || true)
  echo "cluster $cid: $n jobs, $ok exit 0, $((n - ok)) other  ($log)"
  [ $ok -lt $n ] && bad=1
  [ -e $G/active/$c ] && mv $G/active/$c $G/done/ || true
done
exit $bad
