#!/bin/bash
# Round 8: for each given run (decode already submitted): wait for a clean decode, hit fraction, then - only if board 3
# (yaml trig) is the highest-hit board - steps 5-7, step 8 (16 merged files/job, 4000 MB), merged==hits check.
# Any non-zero decode exit or hold, or another trigger board, is logged and the run is left alone.
# usage: r8_auto.sh run5 run11 ...
W=/uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain
P=/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam
E=/eos/uscms/store/user/murtazas/bias_scans_2026-11/desy_may2025
LOG=$W/r8_auto.log
source $P/condor_at_lxplus/envs/load_python39.sh >/dev/null 2>&1
cd $W/desy_may2025
todo="$*"
while [ -n "$todo" ]; do
  left=""
  for run in $todo; do
    t=$($W/tally.sh desy_may2025 decoding dec_$run | grep "^dec_$run ")
    sub=$(echo "$t" | sed 's/.*submitted=\([0-9]*\).*/\1/'); term=$(echo "$t" | sed 's/.*terminated=\([0-9]*\).*/\1/')
    if echo "$t" | grep -q "nonzero=[1-9]\|holds=[1-9]"; then echo "$(date +%T) $run DECODE PROBLEM: $t" >> $LOG; continue; fi
    if [ "$term" != "$sub" ]; then left="$left $run"; continue; fi
    echo "$(date +%T) $run decode done: $t; hits $(ls $E/$run/hits | wc -l), filler-only $(cat condor_logs/decoding/dec_$run/*.stdout | grep -c 'No main data')" >> $LOG
    grep -q "^$run," hitfrac.csv || nice python $W/hitfrac.py $E/$run/hits $run 10 >> hitfrac.csv
    top=$(grep "^$run," hitfrac.csv | awk -F, '{m=5; for(i=6;i<=8;i++) if($i>$m) m=i; print m-5}')
    echo "$(date +%T) $run hitfrac $(grep "^$run," hitfrac.csv)" >> $LOG
    if [ "$top" != "3" ]; then echo "$(date +%T) $run ROLE-CHECK: highest-hit board $top, yaml trig 3; left for a decision" >> $LOG; continue; fi
    $W/steps567.sh desy_may2025 DESY_TB_2025May_main.yaml $run >> $LOG 2>&1 || { echo "$(date +%T) $run STEPS567-FAILED" >> $LOG; continue; }
    python $P/condor_at_lxplus/submit/lpc/submit_extract_events_by_path_lpc.py -d bias_scans_2026-11/desy_may2025/$run/merged_hits \
      -t tracks/$run -o bias_scans_2026-11/desy_may2025/$run/extract -c $P/board_configs_yaml/DESY_TB_2025May_main.yaml -r $run \
      --cal_table cal_tables/${run}_cal_table.csv --files_per_job 16 --request_memory 4000 --condor_tag s8_$run < /dev/null 2>&1 \
      | grep "submitted to" | sed "s/^/$(date +%T) $run step8 /" >> $LOG
    nice -n 19 python $W/merge_check.py $E/$run 10 > merge_check_$run.txt 2>&1
    echo "$(date +%T) $run $(tail -1 merge_check_$run.txt)" >> $LOG
  done
  todo=$left
  [ -n "$todo" ] && sleep 300
done
echo "$(date +%T) r8_auto done" >> $LOG
