#!/bin/bash
# rescue_watch_2026-11-24.sh (2026-11-24): step-12 rescue watcher. LPC removes jobs that run more than 2 days; six
# bootstrap jobs (CE run31: 86580953.66/.77, 86580954.42/.100; DESY May run45: 5043330.66/.226) were removed while
# the /uscms_data quota blocked writes to their job event logs, so no end event exists and the chain's step-12 waiter
# never returns. Their tracks were resubmitted one per job (the rescue clusters). This watcher waits for the rescue
# clusters, notes per combination how many rescued tracks have an output, then stops the stuck waiter (only if its
# command line is unchanged), so the chain takes its own "some jobs did not exit 0; continuing" path to step 13, and
# moves the waiter's gate records to done/ as the waiter would have.
# usage: rescue_watch_2026-11-24.sh <driver dir> <chain log> <bootstrap output dir> <rescue dir> <waiter pid> <waiter cids...> -- <rescue cids...>
set -u
B=$1; CL=$2; OUT=$3; RD=$4; WP=$5; shift 5
W=""; while [ $# -gt 0 ] && [ "$1" != -- ]; do W="$W $1"; shift; done
[ $# -gt 0 ] && shift
[ $# -gt 0 ] || { echo "no rescue clusters given"; exit 2; }
ts() { date '+%F %T'; }
echo "[$(ts)] repair (watcher pid $$ on $(hostname)): LPC removed jobs of clusters$W at its 2-day limit while the /uscms_data quota blocked their job-log writes (no end events, so the step-12 waiter never returns); their tracks were resubmitted one per job as clusters $*; waiting on those" >> $CL
$B/wait_clusters.sh "$@" >> $CL 2>&1 || true
for l in $RD/input_list_*.txt; do
  combo=$(basename $l .txt); combo=${combo#input_list_}
  n=0; have=0
  for s in $(cat $l); do n=$((n + 1)); [ -s $OUT/$combo/${s}_boot.parquet ] && have=$((have + 1)); done
  echo "[$(ts)] repair: $combo: $have of $n rescued tracks have an output" >> $CL
done
want="/bin/bash $B/wait_clusters.sh$W "
got=$(tr '\0' ' ' < /proc/$WP/cmdline 2>/dev/null || true)
if [ "$got" = "$want" ]; then
  echo "[$(ts)] repair: stopping the step-12 waiter pid $WP; the chain continues through its own failure path" >> $CL
  kill $WP
  for c in $W; do [ -e $B/gate/active/$c ] && mv $B/gate/active/$c $B/gate/done/; done
  echo "[$(ts)] repair: watcher done" >> $CL
else
  echo "[$(ts)] repair: waiter pid $WP is gone or changed (command line '$got'); nothing stopped" >> $CL
fi
