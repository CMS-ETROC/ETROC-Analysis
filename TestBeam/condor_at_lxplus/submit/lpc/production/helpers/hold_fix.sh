#!/bin/bash
# Dec 2025 step 8: for <run>, find this task's jobs held for memory (HoldReasonCode 34) under tag s8r9_<run>, condor_rm them,
# and resubmit exactly their items (one merged file per job) at 64000 MB under tag s8c9_<run>_<HHMMSS>.
# usage: hold_fix.sh <run>
run=$1
W=/uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain/desy_dec2025
P=/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam
source $P/condor_at_lxplus/envs/load_python39.sh >/dev/null 2>&1
cd $W
tag=s8c9_${run}_$(date +%H%M%S)
declare -A items
for s in lpcschedd4 lpcschedd5 lpcschedd6; do
  while read cl pr ul; do
    c=$(basename $(dirname $ul))
    it=$(sed -n "$((pr + 1))p" condor_scripts/extract_events/s8r9_$run/$c/input_list.txt)
    items[$c]="${items[$c]} $it"
    /bin/sh $(which condor_rm) -name $s.fnal.gov $cl.$pr > /dev/null && echo "removed $s $cl.$pr ($c: $it)"
  done < <(/bin/sh $(which condor_q) -name $s.fnal.gov -constraint "regexp(\"s8r9_$run/\", UserLog) && JobStatus==5 && HoldReasonCode==34" -af ClusterId ProcId UserLog 2>/dev/null)
done
[ ${#items[@]} -eq 0 ] && { echo "$run: no memory-held jobs"; exit 0; }
python $P/condor_at_lxplus/submit/lpc/submit_extract_events_by_path_lpc.py -d bias_scans_2026-11/desy_dec2025/$run/merged_hits -t tracks/$run \
  -o bias_scans_2026-11/desy_dec2025/$run/extract -c $P/board_configs_yaml/DESY_TB_2025Dec_BlackBox.yaml -r $run \
  --cal_table cal_tables/${run}_cal_table.csv --files_per_job 1 --request_memory 64000 --condor_tag $tag --dryrun > /dev/null 2>&1
for c in "${!items[@]}"; do
  D=condor_scripts/extract_events/$tag/$c
  printf '%s\n' ${items[$c]} > $D/input_list.txt
  /bin/sh $(which condor_submit) $D/condor_extract_events.jdl < /dev/null 2>&1 | grep "submitted to" | sed "s/^/$run $c resubmitted 64 GB: /"
done
