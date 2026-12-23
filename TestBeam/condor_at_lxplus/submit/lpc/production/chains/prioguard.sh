#!/bin/bash
# Set JobPrio 10 (condor_prio -p 10) on this chain's own step-10 and step-12 clusters, i.e. the clusters recorded
# by gate_submit.sh in gate/active (every one submitted by this chain), once per cluster. Each call is logged in the
# run's chain log and in chain/prio.txt. Loops every 3 minutes; "once" as the first argument does a single pass.
B=/uscms_data/d3/murtazas/bias_scans_mac3; G=$B/gate; PL=$B/chain/prio.txt
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3
mkdir -p $G/prio
while true; do
  for f in $G/active/*; do
    [ -e "$f" ] || continue
    read cid k n log < $f
    [ -e $G/prio/$cid ] && continue
    case $log in */condor_logs/apply_TDC/*) step=10 ;; */condor_logs/bootstrap/*) step=12 ;; *) continue ;; esac
    s=$(grep -m1 "^000 ($cid\." $log | sed -n 's/.*alias=\([^&]*\)&.*/\1/p')
    [ -n "$s" ] || continue
    rel=${log#$B/chain/}; camp=${rel%%/*}; run=$(echo $log | sed -n 's|.*/s1[02]_\([^/]*\)/.*|\1|p')
    out=$(/usr/bin/condor_prio -p 10 -n $s $cid 2>&1); rc=$?
    # check on the schedd: every job of the cluster still in the queue has JobPrio 10
    pv=$(/bin/sh /usr/local/bin/condor_q -name $s $cid -af JobPrio 2>/dev/null)
    pr=$(echo "$pv" | grep . | sort | uniq -c | tr -s ' \n' ' ')
    bad=$(echo "$pv" | grep . | grep -vcx 10)
    msg="[$(date '+%F %T')] $camp $run step$step: condor_prio -p 10 -n $s $cid -> rc $rc ${out:0:100}; JobPrio now (count value):${pr:- no job in queue}"
    echo "$msg" >> $PL; echo "$msg" >> $B/chain/$camp/logs/chain_$run.txt
    [ $rc -eq 0 ] && [ "$bad" = 0 ] && date '+%F %T' > $G/prio/$cid
  done
  [ "$1" = once ] && break
  sleep 180
done
