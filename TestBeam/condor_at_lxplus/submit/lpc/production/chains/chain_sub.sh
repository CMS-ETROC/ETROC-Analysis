#!/bin/bash
# Subset recipe (coordinator, 2026-11-02 ~21:55): steps 9-13b for one CERN SPS October 2025 run on the first k merged
# files only (step 9 --file_pattern "<run>_loop_[0-(k-1)].parquet", k <= 10), outputs in separate tracks_<run>_sub
# directories, step 12 with -n 50 bootstrap resamples and --minimum_nevt 100; step 13b with --min-boot 50 (its default
# 100 is the full-recipe resample target and would drop every 50-resample track).
# State keys <run>_sub in state/. Step 12 is submitted only after the run named <prev> has recorded its step-12
# clusters (state/<prev>_sub.s12.cids), so the runs reach step 12 in the given order; "none" for the first.
# usage: chain_sub.sh <campaign> <run_key> <k> <tracks_per_job> <prev run_key|none>
set -eo pipefail
camp=$1; run=$2; K=$3; TPJ=$4; PREV=$5
B=/uscms_data/d3/murtazas/bias_scans_mac3
P=$B/ETROC-Analysis/TestBeam/condor_at_lxplus
S=$P/submit/lpc
case $camp in
  cern_oct2025_ce) Y=$B/ETROC-Analysis/TestBeam/board_configs_yaml/CERN_TB_2025Oct_CE.yaml; tag=ce ;;
  cern_oct2025_suitcase) Y=$B/ETROC-Analysis/TestBeam/board_configs_yaml/CERN_TB_2025Oct_Suitcase.yaml; tag=sc ;;
  *) echo "unknown campaign $camp"; exit 2 ;;
esac
[ $K -ge 1 ] && [ $K -le 10 ] || { echo "k=$K: a single glob character class covers k <= 10 only; stop"; exit 2; }
C=$B/chain/$camp; R=${run}_sub
EIN=$(/uscms_data/d3/murtazas/stage1_all/extract_dir.sh $camp $run 2>/dev/null || true); EIN=${EIN:-/eos/uscms/store/user/murtazas/bias_scans_2026-11/$camp/$run/extract}   # group area for runs stage 1 wrote there (from 2026-11-16)
ER=bias_scans_2026-11/${camp}_steps/$run
EA=/eos/uscms/store/user/murtazas/$ER
T=tracks_${run}_sub
PAT="${run}_loop_[0-$((K - 1))].parquet"
export X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3
export TMPDIR=$B/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source $P/envs/load_python39.sh >/dev/null 2>&1
cd $C; mkdir -p state logs
L=$C/logs; ST=$C/state/$R
loc() { flock $B/local.lock nice -n 19 "$@"; }
light() { flock $B/light.lock nice -n 19 "$@"; }
ts() { date '+%F %T'; }
RR=$R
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
stage() {
  local step=$1 k=$2 name=$3 dl=$4 cids=""
  if [ ! -s $ST.s$step.cids ]; then
    for jdl in $(grep -o '[^ ]*\.jdl' $dl | sort -u); do
      r=$(PRIO=$tag $B/gate_submit.sh $jdl $k $name) || true
      [ -n "${r%% *}" ] || { echo "[$(ts)] $camp $R step$step: SUBMIT FAILED for $jdl; stop (state/$R.s$step.cids.part kept)"; exit 3; }
      cids="$cids ${r%% *}"
      echo "[$(ts)] $camp $R step$step submitted cluster $r ($jdl)"
      echo "${r%% *}" >> $ST.s$step.cids.part
    done
    [ -n "$cids" ] || { echo "[$(ts)] $camp $R step$step: no JDL in $dl"; exit 3; }
    mv $ST.s$step.cids.part $ST.s$step.cids
  fi
  cids=$(cat $ST.s$step.cids | tr '\n' ' ')
  echo "[$(ts)] $camp $R step$step waiting on clusters $cids"
  if ! $B/wait_clusters.sh $cids; then echo "[$(ts)] $camp $R step$step: some jobs did not exit 0"; return 1; fi
  echo "[$(ts)] $camp $R step$step: all jobs exit 0"
}
echo "[$(ts)] $camp $R chain start on $(hostname): first $K merged files (pattern $PAT), tracks_per_job $TPJ, after $PREV"
for s in 10 12; do [ -e $ST.s$s.cids.part ] && { echo "[$(ts)] $camp $R: partial step-$s submission record, stop"; exit 4; }; done
if ! done_ s9; then
  for c in $EIN/*/; do
    n=$(ls $c | grep -c "^${run}_loop_[0-$((K - 1))]\.parquet$" || true)
    [ $n -eq $K ] || { echo "[$(ts)] $camp $R: $(basename $c) has $n files matching $PAT, expected $K; stop"; exit 2; }
  done
  echo "[$(ts)] $camp $R step9 ($(ls $EIN/$(ls $EIN | head -1) | grep "^${run}_loop_[0-$((K - 1))]\.parquet$" | tr '\n' ' '))"
  qwait 40000
  if ! loc python $P/core/reshape_event_to_track.py -d $EIN -o $EA/$T -c $Y -r $run --file_pattern "$PAT" > $L/s9_$R.txt 2>&1 \
     || grep -aq "FAILED TASK" $L/s9_$R.txt; then
    echo "[$(ts)] $camp $R step9 FAILED (see logs/s9_$R.txt; partial output in $EA/$T must be removed before a rerun); stop"; exit 6
  fi
  for d in $EA/$T/*/; do echo "  $R step9 $(basename $d): $(ls $d/tracks | wc -l) track files"; done
  mark s9
  echo "[$(ts)] $camp $R step9 done"
fi
if ! done_ s10; then
  [ -s $ST.s10.cids ] || python $S/submit_apply_tdc_cuts_lpc.py -d $ER/$T -c $Y -r $run --batch_size 250 \
    --condor_tag s10_$R --dryrun > $L/s10_${R}_dryrun.txt 2>&1
  if ! stage 10 100 mac3_${tag}_s10_$R $L/s10_${R}_dryrun.txt; then
    python $B/s10_retry.py $ST mac3_${tag}_s10_$R $tag || { echo "[$(ts)] $camp $R step10: failed jobs remain (see above); stop"; exit 5; }
  fi
  for d in $EA/$T/*/; do echo "  $R step10 $(basename $d): $(ls $d/time 2>/dev/null | wc -l) time files"; done
  mark s10
fi
if ! done_ s11; then
  echo "[$(ts)] $camp $R step11"
  mkdir -p final_$R
  light python $P/core/count_path_nevts.py -d $EA/$T -o final_$R > $L/s11_$R.txt 2>&1
  mark s11
fi
if ! done_ s12; then
  if [ "$PREV" != none ]; then
    while [ ! -s $C/state/${PREV}_sub.s12.cids ]; do sleep 60; done
  fi
  [ -s $ST.s12.cids ] || python $S/submit_bootstrap_lpc.py -d $ER/$T -o $R -n 50 --minimum_nevt 100 \
    --tracks_per_job $TPJ --condor_tag s12_$R --dryrun > $L/s12_${R}_dryrun.txt 2>&1
  echo "[$(ts)] $camp $R step12 -n 50 --minimum_nevt 100 tracks_per_job $TPJ"
  if ! stage 12 150 mac3_${tag}_s12_$R $L/s12_${R}_dryrun.txt; then
    echo "[$(ts)] $camp $R step12: some jobs exited non-zero (see job logs); continuing"
  fi
  mark s12
fi
if ! done_ s13; then
  echo "[$(ts)] $camp $R step13"
  light python $P/core/fit_bootstrap_results.py -d bootstrap_$R -o final_$R > $L/s13_$R.txt 2>&1
  light python $P/utils/quote_resolution.py -i final_$R/resolution_table_*.csv -o final_$R/quote --label $R --min-boot 50 > $L/s13b_$R.txt 2>&1
  mark s13
  echo "[$(ts)] $camp $R step13 done: step-9/10 intermediates in $EA/$T may now be removed"
fi
echo "[$(ts)] $camp $R chain done"
