#!/bin/bash
# every 10 min: hold_fix.sh for each Dec 2025 run of round 9 (acts only on memory-held step-8 jobs); log to holdloop.log
W=/uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain
while true; do
  for r in run38 run39 run40 run41 run42 run43 run12 run18 run34 run49 run51; do
    out=$($W/hold_fix.sh $r 2>&1 | grep -v "no memory-held")
    [ -n "$out" ] && echo "$(date +%T) $out" >> $W/holdloop.log
  done
  sleep 600
done
