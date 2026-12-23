#!/bin/bash
# Steps 9-13b for one CERN SPS October 2025 run, from the step-8 outputs made by the LPC agent
# (/eos/uscms/store/user/murtazas/bias_scans_2026-11/<campaign>/<run>/extract/<combo>/).
# Resumable: each finished stage leaves state/<run>.<stage>.done; submitted clusters are kept in
# state/<run>.s<N>.cids so a rerun waits on the same clusters instead of resubmitting.
# Condor steps go through gate_submit.sh (job budget shared by both campaigns); step 9 runs one at a
# time (flock), the light local steps on their own lock; nice 19, one thread per process.
# Gates (files in $B): every run except the pilot waits for go10 before step 10 and for tpj (tracks per
# job) before step 12, unless tracks_per_job is given; suitcase runs also wait for sc_go12 before step 12
# (chains started before 22:00; never written after the subset recipe) or, for chains started later, for
# go12_<campaign>_<run>.
# chain_c9.sh (2026-11-12) = chain.sh with two changes. Step 9 runs on the pool, one job per board combination
# (stage2_all/submit_reshape_lpc.py: the worker runs the unchanged core script on a local copy of one combination
# and checks its stage-out), instead of one run at a time on the login node. In front of it stands the depth gate
# (stage2_all/depth_gate.sh; depth in $B/depth9): CE runs before suitcase runs, in run order, and only while fewer
# than DEPTH other runs of this driver are between the start of step 9 and the quote.
# usage: chain_c9.sh <campaign> <run_key> [tracks_per_job] [pilot]
set -eo pipefail
camp=$1; run=$2; TPJ=${3:-}; PILOT=${4:-}
B=/uscms_data/d3/murtazas/bias_scans_mac3
P=$B/ETROC-Analysis/TestBeam/condor_at_lxplus
S=$P/submit/lpc
SR=/uscms_data/d3/murtazas/stage2_all
case $camp in
  cern_oct2025_ce) Y=$B/ETROC-Analysis/TestBeam/board_configs_yaml/CERN_TB_2025Oct_CE.yaml; tag=ce ;;
  cern_oct2025_suitcase) Y=$B/ETROC-Analysis/TestBeam/board_configs_yaml/CERN_TB_2025Oct_Suitcase.yaml; tag=sc ;;
  *) echo "unknown campaign $camp"; exit 2 ;;
esac
C=$B/chain/$camp
EIN=$(/uscms_data/d3/murtazas/stage1_all/extract_dir.sh $camp $run 2>/dev/null || true); EIN=${EIN:-/eos/uscms/store/user/murtazas/bias_scans_2026-11/$camp/$run/extract}   # group area for runs stage 1 wrote there (from 2026-11-16)
ER=bias_scans_2026-11/${camp}_steps/$run
EA=/eos/uscms/store/user/murtazas/$ER
export X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
export TMPDIR=$B/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source $P/envs/load_python39.sh >/dev/null 2>&1
cd $C; mkdir -p state logs
L=$C/logs; ST=$C/state/$run
loc() { flock $B/local.lock nice -n 19 "$@"; }
light() { flock $B/light.lock nice -n 19 "$@"; }
ts() { date '+%F %T'; }
RR=$run
S9CPU=$(cat $B/s9cpu 2>/dev/null || echo 1); S9MEM=$(cat $B/s9mem 2>/dev/null || echo 4000)  # step-9 job request
qwait() {  # EOS file quota (2026-11-02 22:45): hold step 9 until the user quota has at least $1 free files
  local f n=0
  while f=$($B/eosfree.sh); [ "$f" -lt $1 ]; do
    [ $n -eq 0 ] && echo "[$(ts)] $camp $RR step9 held: EOS user quota has $f free files (< $1)"
    n=1; sleep 300
  done
  [ $n -eq 0 ] || echo "[$(ts)] $camp $RR step9 released: $f free files"
}
done_() { [ -e $ST.$1.done ]; }
mark() { date '+%F %T' > $ST.$1.done; }
stage() {  # stage <step> <K> <JobBatchName> <dryrun log>: submit every JDL the dry run printed (once), wait
  local step=$1 k=$2 name=$3 dl=$4 cids=""
  if [ ! -s $ST.s$step.cids ]; then
    for jdl in $(grep -o '[^ ]*\.jdl' $dl | sort -u); do
      r=$(PRIO=$tag $B/gate_submit.sh $jdl $k $name) || true
      # a failed submission stops the chain (exit, also when stage runs inside "||"), leaving the .part record
      [ -n "${r%% *}" ] || { echo "[$(ts)] $camp $run step$step: SUBMIT FAILED for $jdl; stop (state/$run.s$step.cids.part kept)"; exit 3; }
      cids="$cids ${r%% *}"
      echo "[$(ts)] $camp $run step$step submitted cluster $r ($jdl)"
      echo "${r%% *}" >> $ST.s$step.cids.part
    done
    [ -n "$cids" ] || { echo "[$(ts)] $camp $run step$step: no JDL in $dl"; return 1; }
    mv $ST.s$step.cids.part $ST.s$step.cids
  fi
  cids=$(cat $ST.s$step.cids | tr '\n' ' ')
  echo "[$(ts)] $camp $run step$step waiting on clusters $cids"
  if ! $B/wait_clusters.sh $cids; then echo "[$(ts)] $camp $run step$step: some jobs did not exit 0"; return 1; fi
  echo "[$(ts)] $camp $run step$step: all jobs exit 0"
}
echo "[$(ts)] $camp $run chain start on $(hostname) (input $EIN)"
for s in 9 10 12; do [ -e $ST.s$s.cids.part ] && { echo "[$(ts)] $camp $run: partial step-$s submission record, stop"; exit 4; }; done
if ! done_ s9; then
  DG_B=$B $SR/depth_gate.sh $camp $run $([ $tag = ce ] && echo 0 || echo 1) || { echo "[$(ts)] $camp $run: the depth gate failed; stop"; exit 7; }
  S9CPU=$(cat $B/s9cpu 2>/dev/null || echo 1); S9MEM=$(cat $B/s9mem 2>/dev/null || echo 4000)  # read again after the gate: the wait can be long
  echo "[$(ts)] $camp $run step9 (pool, one job per board combination)"
  qwait 40000
  [ -s $ST.s9.cids ] || nice -n 19 python $SR/submit_reshape_lpc.py --pipeline $P -d $EIN -o $EA/tracks -c $Y -r $run \
    --condor_tag s9_$run --request_cpus $S9CPU --request_memory $S9MEM --dryrun > $L/s9_${run}_dryrun.txt 2>&1 \
    || { echo "[$(ts)] $camp $run step9: the submit dry run failed (see logs/s9_${run}_dryrun.txt); stop"; exit 6; }
  if ! stage 9 4 mac3_${tag}_s9_$run $L/s9_${run}_dryrun.txt; then
    echo "[$(ts)] $camp $run step9 FAILED (job output in condor_logs/reshape/s9_$run/; before a rerun remove the partial output in $EA/tracks and state/$run.s9.cids); stop"; exit 6
  fi
  for d in $EA/tracks/*/; do echo "  $run step9 $(basename $d): $(ls $d/tracks | wc -l) track files"; done
  mark s9
  echo "[$(ts)] $camp $run step9 done"
fi
if ! done_ s10; then
  [ -n "$PILOT" ] || while [ ! -e $B/go10 ]; do sleep 120; done
  # README defaults (raw-code TOA window 100-500, distance factor 3, no --convert-first); 250 track files per job
  [ -s $ST.s10.cids ] || python $S/submit_apply_tdc_cuts_lpc.py -d $ER/tracks -c $Y -r $run --batch_size 250 \
    --condor_tag s10_$run --dryrun > $L/s10_${run}_dryrun.txt 2>&1
  if ! stage 10 100 mac3_${tag}_s10_$run $L/s10_${run}_dryrun.txt; then
    python $B/s10_retry.py $ST mac3_${tag}_s10_$run $tag || { echo "[$(ts)] $camp $run step10: failed jobs remain (see above); stop"; exit 5; }
  fi
  for d in $EA/tracks/*/; do echo "  $run step10 $(basename $d): $(ls $d/time 2>/dev/null | wc -l) time files"; done
  mark s10
  if [ -n "$PILOT" ]; then date "+%F %T" > $B/go10; echo "[$(ts)] $camp $run pilot passed step 10: go10 written"; fi
fi
if ! done_ s11; then
  echo "[$(ts)] $camp $run step11"
  mkdir -p final_$run
  light python $P/core/count_path_nevts.py -d $EA/tracks -o final_$run > $L/s11_$run.txt 2>&1
  mark s11
fi
if ! done_ s12; then
  if [ -z "$TPJ" ]; then
    while [ ! -s $B/tpj ]; do sleep 120; done
    TPJ=$(cat $B/tpj)
  fi
  # suitcase full-statistics runs (from 22:00 only the control): step 12 waits for its own go file
  if [ $tag = sc ]; then while [ ! -e $B/go12_${camp}_$run ]; do sleep 120; done; fi
  # --minimum_nevt 100 = bootstrap.py and quote_resolution default (the submit-script default is 1000)
  [ -s $ST.s12.cids ] || python $S/submit_bootstrap_lpc.py -d $ER/tracks -o $run --minimum_nevt 100 \
    --tracks_per_job $TPJ --condor_tag s12_$run --dryrun > $L/s12_${run}_dryrun.txt 2>&1
  echo "[$(ts)] $camp $run step12 tracks_per_job $TPJ"
  stage 12 150 mac3_${tag}_s12_$run $L/s12_${run}_dryrun.txt || echo "[$(ts)] $camp $run step12: some jobs exited non-zero (see job logs); continuing"
  mark s12
fi
if ! done_ s13; then
  echo "[$(ts)] $camp $run step13"
  light python $P/core/fit_bootstrap_results.py -d bootstrap_$run -o final_$run > $L/s13_$run.txt 2>&1
  light python $P/utils/quote_resolution.py -i final_$run/resolution_table_*.csv -o final_$run/quote --label $run > $L/s13b_$run.txt 2>&1
  mark s13
  echo "[$(ts)] $camp $run step13 done: step-9/10 intermediates in $EA/tracks may now be removed"
fi
echo "[$(ts)] $camp $run chain done"
