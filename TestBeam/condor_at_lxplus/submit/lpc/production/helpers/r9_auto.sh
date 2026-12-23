#!/bin/bash
# Round 9, Dec 2025: watch s67 jobs and decodes; s67 exit 0 -> copy cal table / tracks / alignment in (no overwrite) ->
# step 8 (1 merged file/job, 48000 MB, tag s8r9_<run>); clean decode -> dec_post_decode.sh. Problems are logged, run left alone.
# usage: r9_auto.sh "<s67 runs>" "<decode runs>"
W=/uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain
P=/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam
C=$W/desy_dec2025; LOG=$W/r9_auto.log
s67="$1"; dec="$2"
source $P/condor_at_lxplus/envs/load_python39.sh >/dev/null 2>&1
nmine() {
  for s in lpcschedd4 lpcschedd5 lpcschedd6; do
    /bin/sh $(which condor_q) -name $s.fnal.gov -constraint 'regexp("agent-handoff/bias-ni-2026-11", UserLog) && (JobStatus<=2 || JobStatus==5)' -af ClusterId 2>/dev/null
  done | wc -l
}
cd $C
while [ -n "$s67$dec" ]; do
  left=""
  for run in $dec; do
    t=$($W/tally.sh desy_dec2025 decoding dec_$run | grep "^dec_$run ")
    if echo "$t" | grep -q "nonzero=[1-9]\|holds=[1-9]"; then echo "$(date +%T) $run DECODE PROBLEM: $t" >> $LOG; continue; fi
    sub=$(echo "$t" | sed 's/.*submitted=\([0-9]*\).*/\1/'); term=$(echo "$t" | sed 's/.*terminated=\([0-9]*\).*/\1/')
    if [ "$term" != "$sub" ]; then left="$left $run"; continue; fi
    echo "$(date +%T) $run decode done: $t" >> $LOG
    $W/dec_post_decode.sh $run >> $LOG 2>&1 && s67="$s67 $run"
  done
  dec=$left; left=""
  for run in $s67; do
    L=s67/$run/s67.log
    grep -q "^012 (" $L 2>/dev/null && { echo "$(date +%T) $run s67 HELD" >> $LOG; continue; }
    grep -q "^005 (" $L 2>/dev/null || { left="$left $run"; continue; }
    if ! grep -A1 "^005 (" $L | grep -q "return value 0"; then echo "$(date +%T) $run s67 non-zero exit" >> $LOG; continue; fi
    echo "$(date +%T) $run s67 done: $(grep 'tracks saved' s67/$run/logs_step6_$run.txt | wc -l) combos; $(grep Candidates s67/$run/logs_step7_$run.txt | tr '\n' ' ')" >> $LOG
    [ $(grep -c 'tracks saved' s67/$run/logs_step6_$run.txt) -gt 0 ] || { echo "$(date +%T) $run: no track candidates; no step 8" >> $LOG; continue; }
    need=$(( 4 * $(ls /eos/uscms/store/user/murtazas/bias_scans_2026-11/desy_dec2025/$run/merged_hits | wc -l) ))
    [ $(( $(nmine) + need )) -gt 300 ] && { left="$left $run"; continue; }
    cp -rn s67/$run/tracks/$run tracks/ && cp -n s67/$run/tracks/alignment/${run}_alignment.yaml tracks/alignment/ \
      && cp -n s67/$run/cal_tables/${run}_cal_table.csv cal_tables/ && cp -n s67/$run/logs_step6_$run.txt logs_step6_${run}_s67.txt \
      && cp -n s67/$run/logs_step7_$run.txt logs_step7_${run}_s67.txt || { echo "$(date +%T) $run copy-in failed" >> $LOG; continue; }
    python $P/condor_at_lxplus/submit/lpc/submit_extract_events_by_path_lpc.py -d bias_scans_2026-11/desy_dec2025/$run/merged_hits \
      -t tracks/$run -o bias_scans_2026-11/desy_dec2025/$run/extract -c $P/board_configs_yaml/DESY_TB_2025Dec_BlackBox.yaml -r $run \
      --cal_table cal_tables/${run}_cal_table.csv --files_per_job 1 --request_memory 48000 --condor_tag s8r9_$run < /dev/null 2>&1 \
      | grep "submitted to" | sed "s/^/$(date +%T) $run step8 /" >> $LOG
  done
  s67=$left
  [ -n "$s67$dec" ] && sleep 300
done
echo "$(date +%T) r9_auto done" >> $LOG
