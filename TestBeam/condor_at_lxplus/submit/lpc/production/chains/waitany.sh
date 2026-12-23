#!/bin/bash
# Block up to <minutes>: return early if a chain log gains a stop line (step 9 FAILED, step-10 failures left after the
# quota retry, SUBMIT FAILED, Traceback, partial submission record, step-12 jobs exited non-zero), the memory guard logs
# a new line, or a new state/<run>.s13.done appears; then print the compact status. usage: waitany.sh <minutes>
B=/uscms_data/d3/murtazas/bias_scans_mac3
PAT="; stop|Traceback|SUBMIT FAILED|no JDL|exited non-zero"
end=$(( $(date +%s) + ${1:-60} * 60 ))
cnt() { cat $B/chain/*/logs/chain_*.txt 2>/dev/null | grep -c -E "$PAT"; }
m0=$(cat $B/chain/memguard.txt 2>/dev/null | wc -l); d0=$(ls $B/chain/*/state/*.s13.done 2>/dev/null | wc -l); t0=$(cnt)
while [ $(date +%s) -lt $end ]; do
  t=$(cnt); [ $t -gt $t0 ] && { echo "trouble:"; grep -h -E "$PAT" $B/chain/*/logs/chain_*.txt | sort | tail -$((t - t0)); break; }
  m=$(cat $B/chain/memguard.txt 2>/dev/null | wc -l); [ $m -gt $m0 ] && { echo "memguard +$((m - m0))"; tail -$((m - m0)) $B/chain/memguard.txt | head -5; break; }
  d=$(ls $B/chain/*/state/*.s13.done 2>/dev/null | wc -l); [ $d -gt $d0 ] && { echo "new step-13 done"; break; }
  sleep 300
done
$B/brief.sh
echo "EOS free files: $($B/eosfree.sh); quota holds: $(tail -1 $B/gate/quota_wait.txt 2>/dev/null)"
