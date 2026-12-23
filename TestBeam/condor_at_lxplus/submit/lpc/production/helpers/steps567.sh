#!/bin/bash
# Local steps 5 (merge), 6 (path finding, --find_alignment --seed 1), 7 (coverage reduction) for one run.
# usage: steps567.sh <campaign> <yaml file name> <run_key>   (run from anywhere)
# EOS layout: /eos/uscms/store/user/murtazas/bias_scans_2026-11/<campaign>/<run_key>/{hits,merged_hits}
# Local outputs: work/chain/<campaign>/{cal_tables,tracks,logs_step*}
set -eo pipefail
camp=$1; yaml=$2; run=$3
P=/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam
W=/uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain/$camp
E=/eos/uscms/store/user/murtazas/bias_scans_2026-11/$camp/$run
source $P/condor_at_lxplus/envs/load_python39.sh >/dev/null 2>&1
cd $W
if [ ! -d $E/merged_hits ]; then
  nice python $P/condor_at_lxplus/utils/merge_feathers.py \
    -d ../../../../eos/uscms/store/user/murtazas/bias_scans_2026-11/$camp/$run/hits -n 10 > logs_step5_$run.txt 2>&1
fi
echo "$run step5: $(ls $E/hits | wc -l) hits -> $(ls $E/merged_hits | wc -l) merged"
nice python $P/condor_at_lxplus/core/path_finder.py -p $E/merged_hits --cal-label cal_tables/$run \
  --track-label tracks/$run -c $P/board_configs_yaml/$yaml -r $run --find_alignment --seed 1 > logs_step6_$run.txt 2>&1
echo "$run step6: $(grep -c 'tracks saved' logs_step6_$run.txt) combos; $(grep 'tracks saved' logs_step6_$run.txt | sed 's/.*Combo (\(.*\)): \([0-9]*\) tracks.*/\1=\2/' | tr '\n' ' ')"
grep -i "warn\|residual" logs_step6_$run.txt | grep -v "max residual 0.0[0-9][0-9] mm" | cut -c 25-300 || true
nice python $P/condor_at_lxplus/utils/select_tracks_by_coverage.py -f tracks/$run > logs_step7_$run.txt 2>&1
echo "$run step7: $(grep 'Candidates:' logs_step7_$run.txt | tr '\n' ' ')"
grep -A6 "Pixel coverage" logs_step7_$run.txt | grep "^board" | awk '$3!="100.00%"' || true
