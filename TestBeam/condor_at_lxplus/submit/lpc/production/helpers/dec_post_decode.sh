#!/bin/bash
# Dec 2025, after a clean decode of <run>: hit fraction, step 5 merge (login node), merged==hits check, steps 6-7 as a
# condor job (s67, 48 GB; the login node cannot run path_finder on ~500 MB merged files). usage: dec_post_decode.sh <run>
set -eo pipefail
run=$1
W=/uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain
P=/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam
E=/eos/uscms/store/user/murtazas/bias_scans_2026-11/desy_dec2025/$run
source $P/condor_at_lxplus/envs/load_python39.sh >/dev/null 2>&1
cd $W/desy_dec2025
echo "$run hits $(ls $E/hits | wc -l) files $(du -sh $E/hits | cut -f1)"
grep -q "^$run," hitfrac.csv || nice python $W/hitfrac.py $E/hits $run 10 >> hitfrac.csv
grep "^$run," hitfrac.csv
[ -d $E/merged_hits ] || nice python $P/condor_at_lxplus/utils/merge_feathers.py \
  -d ../../../../eos/uscms/store/user/murtazas/bias_scans_2026-11/desy_dec2025/$run/hits -n 10 > logs_step5_$run.txt 2>&1
echo "$run merged $(ls $E/merged_hits | wc -l)"
nice -n 19 python $W/merge_check.py $E 10 > merge_check_$run.txt 2>&1 || true
tail -n 1 merge_check_$run.txt
mkdir -p s67/$run
sed "s/run38/$run/g" s67/run38/s67.jdl > s67/$run/s67.jdl
/bin/sh $(which condor_submit) s67/$run/s67.jdl < /dev/null 2>&1 | grep "submitted to" | sed "s/^/$run s67 /"
