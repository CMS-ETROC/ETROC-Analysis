#!/bin/bash
# Submit step-4 decoding for campaigns 3 and 4, one run at a time, keeping this task's
# queued jobs (idle+running+held, UserLog under this handoff record) <= 300.
# Lines of the plan: <campaign> <raw base dir> <files_per_job>
W=/uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain
P=/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam
LOG=$W/decode_feeder.log
L=/eos/uscms/store/user/lpcmtdstudies
source $P/condor_at_lxplus/envs/load_python39.sh >/dev/null 2>&1
nmine() {
  for s in lpcschedd4 lpcschedd5 lpcschedd6; do
    /bin/sh $(which condor_q) -name $s.fnal.gov -constraint 'regexp("agent-handoff/bias-ni-2026-11", UserLog) && JobStatus<=2 || regexp("agent-handoff/bias-ni-2026-11", UserLog) && JobStatus==5' -af ClusterId 2>/dev/null
  done | wc -l
}
while read camp base k; do
  cd $W/$camp
  while read run dir; do
    [ -f condor_scripts/decoding/dec_$run/condor_decoding.jdl ] && continue
    n=$(ls $L/$base/$dir | grep -c -E '^file.*\.(bin|dat)$')
    need=$(( (n + k - 1) / k ))
    while [ $(( $(nmine) + need )) -gt 300 ]; do sleep 120; done
    out=$(python $P/condor_at_lxplus/submit/lpc/submit_decoding_lpc.py -d $L/$base/$dir \
          -o bias_scans_2026-11/$camp/$run --files_per_job $k --condor_tag dec_$run < /dev/null 2>&1 | grep -i "submitted to\|error" | tr '\n' ' ')
    echo "$(date +%T) $camp $run files=$n jobs=$need :: $out" >> $LOG
    sleep 5
  done < runs.txt
done <<'EOF'
cern_oct2025_ce CERN_tb_data_Oct2025_CE 20
cern_oct2025_suitcase CERN_tb_data_Oct2025_suitcase 50
desy_may2025 desy_tb_data_May2025/main_tele 50
EOF
echo "$(date +%T) feeder done" >> $LOG
