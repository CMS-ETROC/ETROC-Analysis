#!/bin/bash
# Release this task's jobs held for exceeding memory (HoldReasonCode 34), with a larger
# RequestMemory: below 16000 -> 16000, else -> 32000; at 32000 they stay held (reported).
# Only jobs whose UserLog lies under this task's handoff record are touched.
LOG=/uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain/memguard.log
C='regexp("agent-handoff/bias-ni-2026-11", UserLog) && JobStatus==5 && HoldReasonCode==34'
while true; do
  for s in lpcschedd4.fnal.gov lpcschedd5.fnal.gov lpcschedd6.fnal.gov; do
    /bin/sh $(which condor_q) -name $s -constraint "$C" -af ClusterId ProcId RequestMemory 2>/dev/null |
    while read c p m; do
      if [ "$m" -lt 16000 ]; then new=16000; elif [ "$m" -lt 32000 ]; then new=32000; else
        echo "$(date +%T) $s $c.$p still held at $m MB" >> $LOG; continue; fi
      /bin/sh $(which condor_qedit) -name $s $c.$p RequestMemory $new >/dev/null 2>&1 &&
      /bin/sh $(which condor_release) -name $s $c.$p >/dev/null 2>&1 &&
      echo "$(date +%T) $s $c.$p RequestMemory $m -> $new, released" >> $LOG
    done
  done
  sleep 60
done
