#!/bin/bash
# For campaigns 3 and 4: once a run's decode jobs have all ended with exit 0, compute its per-board
# hit fractions (hitfrac.py), and if the yaml trigger board is the board with the highest fraction,
# run steps 5-7 (steps567.sh) and submit step 8 (step8.sh, 4 files/job) within the 300-job cap.
# Runs whose highest board is not the yaml trigger are logged as ROLE-CHECK and left for a decision.
W=/uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain
P=/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam
LOG=$W/upstream_daemon.log
source $P/condor_at_lxplus/envs/load_python39.sh >/dev/null 2>&1
nmine() {
  for s in lpcschedd4 lpcschedd5 lpcschedd6; do
    /bin/sh $(which condor_q) -name $s.fnal.gov -constraint 'regexp("agent-handoff/bias-ni-2026-11", UserLog) && (JobStatus<=2 || JobStatus==5)' -af ClusterId 2>/dev/null
  done | wc -l
}
yaml_of() { case $1 in cern_oct2025_ce) echo CERN_TB_2025Oct_CE.yaml;; cern_oct2025_suitcase) echo CERN_TB_2025Oct_Suitcase.yaml;; desy_may2025) echo DESY_TB_2025May_main.yaml;; esac; }
while true; do
  pending=0
  for camp in cern_oct2025_ce cern_oct2025_suitcase desy_may2025; do
    cd $W/$camp || continue
    [ -f hitfrac.csv ] || echo "run_key,n_files,triggers,events_with_hits,ft0,ft1,ft2,ft3,fh0,fh1,fh2,fh3" > hitfrac.csv
    while read run dir <&3; do
      [ -f .s8_done_$run ] || [ -f .skip_$run ] && continue
      pending=1
      L=condor_logs/decoding/dec_$run/decoding.log
      [ -f $L ] || continue
      tot=$(wc -l < condor_scripts/decoding/dec_$run/input_list.txt)
      ok=$(grep -A1 "Job terminated" $L | grep -c "return value 0")
      bad=$(grep -A1 "Job terminated" $L | grep -c "return value [1-9]")
      if [ $bad -gt 0 ]; then echo "$(date +%T) $camp $run DECODE-FAILED $bad job(s)" >> $LOG; touch .skip_$run; continue; fi
      [ $ok -lt $tot ] && continue
      yaml=$(yaml_of $camp)
      grep -q "^$run," hitfrac.csv || nice python $W/hitfrac.py /eos/uscms/store/user/murtazas/bias_scans_2026-11/$camp/$run/hits $run 10 >> hitfrac.csv
      top=$(grep "^$run," hitfrac.csv | awk -F, '{m=5; for(i=6;i<=8;i++) if($i>$m) m=i; print m-5}')
      trig=$(python -c "import yaml; c=yaml.safe_load(open('$P/board_configs_yaml/$yaml'))['$run']; print([b for b in range(4) if c[b]['role']=='trig'][0])")
      if [ "$top" != "$trig" ]; then
        echo "$(date +%T) $camp $run ROLE-CHECK highest-hit board $top, yaml trig $trig: $(grep "^$run," hitfrac.csv)" >> $LOG
        touch .skip_$run; continue
      fi
      if [ ! -d tracks/$run ]; then
        $W/steps567.sh $camp $yaml $run >> $LOG 2>&1 || { echo "$(date +%T) $camp $run STEPS567-FAILED" >> $LOG; touch .skip_$run; continue; }
      fi
      nm=$(ls /eos/uscms/store/user/murtazas/bias_scans_2026-11/$camp/$run/merged_hits | wc -l)
      need=$(( 4 * ((nm + 3) / 4) ))
      [ $(( $(nmine) + need )) -gt 300 ] && continue
      $W/step8.sh $camp $yaml $run 4 >> $LOG 2>&1 && touch .s8_done_$run
      echo "$(date +%T) $camp $run step8 submitted ($need jobs)" >> $LOG
    done 3< runs.txt
  done
  [ $pending -eq 0 ] && { echo "$(date +%T) daemon done" >> $LOG; exit 0; }
  sleep 300
done
