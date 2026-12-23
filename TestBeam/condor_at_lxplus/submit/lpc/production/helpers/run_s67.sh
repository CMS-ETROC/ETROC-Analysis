#!/bin/bash
# Steps 6-7 for one run on a worker (the login node's 16 GB ulimit -v is below what path_finder.py needs on
# ~500 MB merged feathers). Same commands as work/chain/steps567.sh.
# args: <campaign> <run_key> <yaml file name>
set -euo pipefail
camp=$1; run=$2; yaml=$3
set +u
source /cvmfs/sft.cern.ch/lcg/views/LCG_104d/x86_64-el9-gcc13-opt/setup.sh
set -u
E=/eos/uscms/store/user/murtazas/bias_scans_2026-11/$camp/$run/merged_hits
mkdir -p merged
for f in $(xrdfs root://cmseos.fnal.gov ls $E); do xrdcp -s root://cmseos.fnal.gov/$f merged/; done
ls -la merged
python core/path_finder.py -p $PWD/merged --cal-label cal_tables/$run --track-label tracks/$run \
  -c $yaml -r $run --find_alignment --seed 1 > logs_step6_$run.txt 2>&1
python utils/select_tracks_by_coverage.py -f tracks/$run > logs_step7_$run.txt 2>&1
rm -f merged/*.feather
tail -3 logs_step6_$run.txt
grep "Candidates:" logs_step7_$run.txt
