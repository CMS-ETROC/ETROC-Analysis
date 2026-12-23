#!/bin/bash
# Block until: at least N step-12 jobs of <campaign>/<run> ended, or a chain log reports trouble, or the
# memory guard logged a new line, or the feeder logged a new line containing a warning word.
# usage: waitcond.sh <campaign> <run> <N>
B=/uscms_data/d3/murtazas/bias_scans_mac3
camp=$1; run=$2; N=${3:-10}
m0=$(cat $B/chain/memguard.txt 2>/dev/null | wc -l)
f0=$(grep -c -E "non-zero|differ|ROLE-CHECK|FAILED" $B/chain/feeder.txt 2>/dev/null)
while true; do
  e=$(cat $B/chain/$camp/condor_logs/bootstrap/s12_$run/*/time/bootstrap.log 2>/dev/null | grep -c "^00[59] ")
  [ $e -ge $N ] && { echo "$camp $run step12: $e jobs ended"; break; }
  grep -q -E "some jobs|Traceback|partial|SUBMIT FAILED|no JDL" $B/chain/*/logs/chain_*.txt 2>/dev/null && { echo "trouble in a chain log"; break; }
  m=$(cat $B/chain/memguard.txt 2>/dev/null | wc -l); [ $m -gt $m0 ] && { echo "memguard logged $((m - m0)) new lines"; break; }
  f=$(grep -c -E "non-zero|differ|ROLE-CHECK|FAILED" $B/chain/feeder.txt 2>/dev/null); [ $f -gt $f0 ] && { echo "feeder logged a warning"; break; }
  sleep 300
done
date '+%F %T'
