#!/bin/bash
# Launches chain.sh for each CERN October 2025 run once its step 8 (run by the LPC agent's daemon) is
# complete: every step-8 job the daemon submitted (count from its "step8 submitted (N jobs)" line) has a
# termination with return value 0 in the job event logs, and every combo directory holds one parquet per
# merged feather. Suitcase runs are launched only once every CE run has finished step 9 (marker sc_go9), so the
# serial step 9 does CE first. Checks every 15 minutes; writes sc_go12 once every CE run has submitted its step 12.
# Runs listed in $B/skip are not launched. usage: feeder.sh
B=/uscms_data/d3/murtazas/bias_scans_mac3
W=/uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain
DL=$W/upstream_daemon.log
E=/eos/uscms/store/user/murtazas/bias_scans_2026-11
FL=$B/chain/feeder.txt
ts() { date '+%F %T'; }
once() { grep -qF "$1" $FL 2>/dev/null || echo "[$(ts)] $1" >> $FL; }
cp ${KRB5CCNAME#FILE:} /tmp/krb5cc_58548_mac3 2>/dev/null && chmod 600 /tmp/krb5cc_58548_mac3 && export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3
echo "[$(ts)] feeder start on $(hostname)" >> $FL
while true; do
  left=0
  if [ ! -e $B/sc_go9 ]; then
    n=0; for r in $(awk '{print $1}' $W/cern_oct2025_ce/runs.txt); do [ -e $B/chain/cern_oct2025_ce/state/$r.s9.done ] && n=$((n + 1)); done
    [ $n -eq 9 ] && { date '+%F %T' > $B/sc_go9; echo "[$(ts)] all 9 CE runs passed step 9: sc_go9 written" >> $FL; }
  fi
  for camp in cern_oct2025_ce cern_oct2025_suitcase; do
    C=$B/chain/$camp; mkdir -p $C/state $C/logs
    if [ $camp = cern_oct2025_suitcase ] && [ ! -e $B/sc_go9 ]; then left=$((left + 1)); continue; fi
    for run in $(awk '{print $1}' $W/$camp/runs.txt); do
      [ -e $C/state/$run.launched ] && continue
      grep -qx "$camp $run" $B/skip 2>/dev/null && continue
      left=$((left + 1))
      grep -q " $camp $run ROLE-CHECK" $DL && once "$camp $run: ROLE-CHECK in the daemon log (no step 8)"
      grep -q " $camp $run \(DECODE-FAILED\|STEPS567-FAILED\)" $DL && once "$camp $run: $(grep " $camp $run \(DECODE-FAILED\|STEPS567-FAILED\)" $DL | tail -1)"
      line=$(grep " $camp $run step8 submitted" $DL | tail -1)
      [ -n "$line" ] || continue
      nj=$(echo "$line" | sed 's/.*(\([0-9]*\) jobs).*/\1/')
      logs=$(find $W/$camp/condor_logs/extract_events/s8_$run -name '*.log' 2>/dev/null)
      [ -n "$logs" ] || continue
      term=$(cat $logs | grep -c "Job terminated" || true)
      ok=$(cat $logs | grep -A1 "Job terminated" | grep -c "return value 0" || true)
      [ $term -gt $ok ] && once "$camp $run: step 8 has $((term - ok)) job(s) with non-zero exit"
      [ "$ok" -ge "$nj" ] || continue
      nm=$(ls $E/$camp/$run/merged_hits | wc -l); bad=""
      for c in $E/$camp/$run/extract/*/; do n=$(ls $c | wc -l); [ $n -eq $nm ] || bad="$bad $(basename $c):$n"; done
      if [ -n "$bad" ]; then once "$camp $run: step-8 jobs all exit 0 but parquet counts differ from the $nm merged files:$bad (held)"; continue; fi
      echo "[$(ts)] $camp $run: step 8 complete ($ok/$nj jobs exit 0, $nm parquet per combo); launching chain" >> $FL
      date '+%F %T' > $C/state/$run.launched
      setsid nohup $B/chain.sh $camp $run >> $C/logs/chain_$run.txt 2>&1 < /dev/null &
      sleep 5
    done
  done
  if [ ! -e $B/sc_go12 ]; then
    n=0; for r in $(awk '{print $1}' $W/cern_oct2025_ce/runs.txt); do [ -s $B/chain/cern_oct2025_ce/state/$r.s12.cids ] && n=$((n + 1)); done
    [ $n -eq 9 ] && { date '+%F %T' > $B/sc_go12; echo "[$(ts)] all 9 CE runs submitted step 12: sc_go12 written" >> $FL; }
  fi
  [ $left -eq 0 ] && { echo "[$(ts)] feeder: every run launched or skipped" >> $FL; [ -e $B/sc_go12 ] && break; }
  sleep 900
done
