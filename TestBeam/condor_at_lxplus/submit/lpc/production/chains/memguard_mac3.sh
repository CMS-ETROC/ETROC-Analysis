#!/bin/bash
# Release this task's jobs held for exceeding their memory request (HoldReasonCode 34), with
# RequestMemory doubled (up to 16000 MB); other holds are only logged. Only jobs whose UserLog
# lies under bias_scans_mac3/ are touched. One condor_q every 3 minutes.
LOG=/uscms_data/d3/murtazas/bias_scans_mac3/chain/memguard.txt
C='regexp("bias_scans_mac3/", UserLog) && JobStatus==5'
while true; do
  /bin/sh $(which condor_q) -constraint "$C" -af GlobalJobId HoldReasonCode RequestMemory 2>/dev/null |
  while read g code m; do
    s=${g%%#*}; j=$(echo $g | cut -d'#' -f2)
    if [ "$code" = "34" ] && [ "$m" -lt 16000 ]; then
      new=$((m * 2)); [ $new -gt 16000 ] && new=16000
      /bin/sh $(which condor_qedit) -name $s $j RequestMemory $new >/dev/null 2>&1 &&
      /bin/sh $(which condor_release) -name $s $j >/dev/null 2>&1 &&
      echo "$(date '+%F %T') $s $j held (memory) at $m MB -> $new MB, released" >> $LOG
    else
      grep -q "$j code $code" $LOG 2>/dev/null || echo "$(date '+%F %T') $s $j held, code $code, RequestMemory $m (left held) $j code $code" >> $LOG
    fi
  done
  sleep 180
done
