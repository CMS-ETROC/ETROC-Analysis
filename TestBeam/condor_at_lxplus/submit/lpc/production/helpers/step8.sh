#!/bin/bash
# step 8 for one run: step8.sh <campaign> <yaml> <run_key> [files_per_job]
set -eo pipefail
camp=$1; yaml=$2; run=$3; k=${4:-4}
P=/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam
cd /uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain/$camp
source $P/condor_at_lxplus/envs/load_python39.sh >/dev/null 2>&1
python $P/condor_at_lxplus/submit/lpc/submit_extract_events_by_path_lpc.py -d bias_scans_2026-11/$camp/$run/merged_hits \
  -t tracks/$run -o bias_scans_2026-11/$camp/$run/extract -c $P/board_configs_yaml/$yaml -r $run \
  --cal_table cal_tables/${run}_cal_table.csv --files_per_job $k --condor_tag s8_$run 2>&1 | grep -i "submitted to\|error\|fail" | sed "s/^/$run /"
