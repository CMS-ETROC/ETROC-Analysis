#!/bin/bash
# tally.sh <campaign> <step dir under condor_logs, e.g. extract_events> <tag prefix, e.g. s8_>
# per tag: terminated / ok (exit 0) / nonzero exit / hold events, from the job event logs
cd /uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain/$1/condor_logs/$2
for t in ${3}*; do
  logs=$(find $t -name '*.log')
  sub=$(cat $logs | grep -c "Job submitted")
  term=$(cat $logs | grep -c "Job terminated")
  ok=$(cat $logs | grep -A1 "Job terminated" | grep -c "return value 0")
  held=$(cat $logs | grep -c "Job was held")
  echo "$t submitted=$sub terminated=$term ok=$ok nonzero=$((term-ok)) holds=$held"
done
