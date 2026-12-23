#!/bin/bash
# Snapshot: last chain-log line per launched run, job counts per (run, step), feeder and memory-guard tails.
B=/uscms_data/d3/murtazas/bias_scans_mac3
date '+%F %T'; hostname
for camp in cern_oct2025_ce cern_oct2025_suitcase; do
  for f in $(ls $B/chain/$camp/logs/chain_*.txt 2>/dev/null | sort -V); do
    r=$(basename $f .txt); printf "%-3s %-6s %s\n" ${camp:13:2} ${r#chain_} "$(tail -1 $f | cut -c1-140)"
  done
done
$B/jobcounts.sh
echo "--- feeder:"; tail -4 $B/chain/feeder.txt 2>/dev/null
echo "--- memguard: $(cat $B/chain/memguard.txt 2>/dev/null | wc -l) lines; $(tail -2 $B/chain/memguard.txt 2>/dev/null)"
echo "chain processes alive: $(pgrep -u $USER -f 'bias_scans_mac3/chain.sh' | wc -l); feeder alive: $(pgrep -u $USER -f 'bias_scans_mac3/feeder.sh' | wc -l); memguard alive: $(pgrep -u $USER -f memguard_mac3.sh | wc -l)"
grep -l -E "some jobs|Traceback|Error|partial" $B/chain/*/logs/chain_*.txt 2>/dev/null | sed 's/^/ATTENTION /'
