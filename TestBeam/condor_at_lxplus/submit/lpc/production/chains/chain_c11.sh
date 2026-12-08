#!/bin/bash
# chain_c11.sh (2026-11-30): steps 9-13b for one run of any campaign whose stage 1 is done, from its step-8 extract
# (stage1_all/extract_dir.sh: the group area for stage-1 runs admitted from 2026-11-16, else the user area).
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
# chain_c10.sh (2026-11-24) = chain_c9.sh plus step 12r between steps 12 and 13. LPC removes any job that runs more than
# 2 days; in step 12 those are the jobs holding the largest tracks, the ones the quote uses. Step 12r reruns the tracks of
# step-12 jobs that were removed by the system (2-day limit or another reason) or ended non-zero, one track per job
# (s12_rescue_build.py writes the condor files; tracks with an output are skipped; jobs removed by hand are not rerun),
# and waits for them. It stops (exit 8) when a job of step 12 has no end event in its log, or when a rescue cluster of
# the run may exist that state/<run>.s12r.cids does not list (a gate_submit.sh for one of its JDLs is alive, a gate record
# points into condor_logs/bootstrap/s12r_<run>/, or a log there holds a submit event). One round: a track lost again
# stays out. Skipped when step 13 is already done (inputs may be gone). gate_submit.sh keeps step-12 and rescue jobs off
# the nodes in $B/badhosts, removes a rescue job after 12 h of running, and waits for a valid Kerberos ticket before
# each submission.
# Other changes from chain_c9.sh: a state marker is written to a temporary file and renamed, and a write that fails in
# stage() stops the chain (it runs without errexit when called with "||"); stage() appends each cluster with the
# external echo (bash's builtin drops an NFS write error that surfaces only at close) and, after the rename, checks that
# the file lists exactly the clusters it submitted; a waiter that finds no cluster or no gate record (exit 2) stops the
# chain instead of passing for "all jobs ended".
# Install or replace only with mv inside $B on cmslpc363: a chain reads the rest of this file from disk when it gets there.
# chain_c11.sh (2026-11-30) = chain_c10.sh with these changes, for every campaign:
#  - Campaign and yaml: the yaml is the one stage 1 used for this run (the single stage1_all/lists/*.txt row
#    '<campaign> <yaml> <run> <raw dir>'; frozen copies in $B/c11/yamls), and the run key must be a top-level key of it.
#    Rerun campaigns end in _r2 (user decision 2 of 2026-11-27: steps 9-13 again, with step 12r, for runs quoted before
#    the rescue existed): the extract is looked up under the real campaign, the yaml is the one the first chain used, and
#    the chain directory and outputs are their own, so the first quotes stay.
#  - Outputs under bias_scans_2026-11/c11/<campaign>/<run>/ (not <campaign>_steps/).
#  - Gates per campaign: go10_<campaign> (written by that campaign's pilot when it passes step 10); no go12 wait.
#  - Depth-gate priority by year, so the queue keeps the user's order (2025, then 2026, then 2024): 2, 3, 4.
#  - Condor names c11_<campaign>_s<N>_<run>; every submission goes through gate_submit.sh as PRIO=sc.
#  - KRB5CCNAME is set here to the cache forward_ticket.sh refreshes for this driver.
#  - Step 9 is also held while /uscms_data/d3 (200 GiB soft limit, shared with the other drivers) is at 190 GiB or more:
#    a full quota would leave step-12 outputs unable to come back and the run's jobs held.
# usage: chain_c11.sh <campaign> <run_key> [tracks_per_job] [pilot]
set -eo pipefail
camp=$1; run=$2; TPJ=${3:-}; PILOT=${4:-}
B=/uscms_data/d3/murtazas/bias_scans_mac3
P=$B/ETROC-Analysis/TestBeam/condor_at_lxplus
S=$P/submit/lpc
SR=/uscms_data/d3/murtazas/stage2_all
WTY=$B/c11/yamls   # frozen copies (cp -p, md5 in yamls.md5) of the yamls stage 1 read from ETROC-Analysis-wt-lpcagent-bias-ni-2026-11
REAL=$camp
case $camp in
  cern_oct2025_ce_r2) REAL=cern_oct2025_ce; Y=$B/ETROC-Analysis/TestBeam/board_configs_yaml/CERN_TB_2025Oct_CE.yaml ;;
  cern_oct2025_suitcase_r2) REAL=cern_oct2025_suitcase; Y=$B/ETROC-Analysis/TestBeam/board_configs_yaml/CERN_TB_2025Oct_Suitcase.yaml ;;
  cern_jun2026_r2) REAL=cern_jun2026; Y=/uscms_data/d3/murtazas/bias_scans_mac2/ETROC-Analysis/TestBeam/board_configs_yaml/CERN_TB_2026Jun_H6.yaml ;;
  *_r2) echo "unknown rerun campaign $camp"; exit 2 ;;
  *) yn=$(awk -v c="$camp" -v r="$run" '$1 == c && $3 == r {print $2}' /uscms_data/d3/murtazas/stage1_all/lists/*.txt | sort -u)        || { echo "$camp $run: cannot read the stage-1 lists"; exit 2; }
     [ "$(echo "$yn" | grep -c .)" -eq 1 ] || { echo "$camp $run: not exactly one yaml in the stage-1 lists ('$yn')"; exit 2; }
     Y=$WTY/$yn ;;
esac
[ -s "$Y" ] || { echo "$camp $run: yaml $Y missing or empty"; exit 2; }
grep -q "^${run}:" "$Y" || { echo "$camp $run: $Y has no top-level key ${run}:"; exit 2; }
case $REAL in *2024*) DP=4 ;; *2026*) DP=3 ;; *) DP=2 ;; esac   # depth-gate priority: 2025, then 2026, then 2024
NB=c11_$camp   # condor JobBatchName prefix
C=$B/chain/$camp
EIN=$(/uscms_data/d3/murtazas/stage1_all/extract_dir.sh $REAL $run 2>/dev/null || true); EIN=${EIN:-/eos/uscms/store/user/murtazas/bias_scans_2026-11/$REAL/$run/extract}   # group area for runs stage 1 wrote there (from 2026-11-16)
ER=bias_scans_2026-11/c11/$camp/$run
EA=/eos/uscms/store/user/murtazas/$ER
export X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3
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
nfswait() {  # /uscms_data/d3 quota (200 GiB soft): hold step 9 while usage is at or above $1 GiB
  local u n=0
  while u=$(quota -w 2>/dev/null | awk '$1 ~ /uscms\/data3$/ {print int($2 / 1048576)}'); [ "${u:-999}" -ge $1 ]; do
    [ $n -eq 0 ] && echo "[$(ts)] $camp $RR step9 held: /uscms_data at ${u:-?} GiB (>= $1)"; n=1; sleep 600
  done
  [ $n -eq 0 ] || echo "[$(ts)] $camp $RR step9 released: /uscms_data at $u GiB"
}
done_() { [ -e $ST.$1.done ]; }
mark() { { date '+%F %T' > $ST.$1.done.new && mv $ST.$1.done.new $ST.$1.done; } || { echo "[$(ts)] $camp $run: could not write state/$run.$1.done; stop"; exit 3; }; }
stage() {  # stage <step> <K> <JobBatchName> <dryrun log>: submit every JDL the dry run printed (once), wait
  local step=$1 k=$2 name=$3 dl=$4 cids="" rc=0
  if [ ! -s $ST.s$step.cids ]; then
    for jdl in $(grep -o '[^ ]*\.jdl' $dl | sort -u); do
      r=$(PRIO=sc $B/gate_submit.sh $jdl $k $name) || true
      # a failed submission stops the chain (exit, also when stage runs inside "||"), leaving the .part record
      [ -n "${r%% *}" ] || { echo "[$(ts)] $camp $run step$step: SUBMIT FAILED for $jdl; stop (state/$run.s$step.cids.part kept)"; exit 3; }
      cids="$cids ${r%% *}"
      echo "[$(ts)] $camp $run step$step submitted cluster $r ($jdl)"
      /bin/echo "${r%% *}" >> $ST.s$step.cids.part \
        || { echo "[$(ts)] $camp $run step$step: could not record cluster ${r%% *} in state/$run.s$step.cids.part; stop"; exit 3; }
    done
    [ -n "$cids" ] || { echo "[$(ts)] $camp $run step$step: no JDL in $dl"; return 1; }
    mv $ST.s$step.cids.part $ST.s$step.cids || { echo "[$(ts)] $camp $run step$step: could not rename state/$run.s$step.cids.part; stop"; exit 3; }
    [ "$(tr '\n' ' ' < $ST.s$step.cids)" = "${cids# } " ] \
      || { echo "[$(ts)] $camp $run step$step: state/$run.s$step.cids does not list exactly the clusters submitted ($cids); stop"; exit 3; }
  fi
  cids=$(cat $ST.s$step.cids | tr '\n' ' ')
  [ -n "${cids// /}" ] || { echo "[$(ts)] $camp $run step$step: state/$run.s$step.cids lists no cluster; stop"; exit 3; }
  echo "[$(ts)] $camp $run step$step waiting on clusters $cids"
  $B/wait_clusters.sh $cids || rc=$?
  [ $rc -ne 2 ] || { echo "[$(ts)] $camp $run step$step: wait_clusters.sh found no cluster or a cluster without a gate record; stop"; exit 3; }
  if [ $rc -ne 0 ]; then echo "[$(ts)] $camp $run step$step: some jobs did not exit 0"; return 1; fi
  echo "[$(ts)] $camp $run step$step: all jobs exit 0"
}
echo "[$(ts)] $camp $run chain_c11 start on $(hostname) (input $EIN; yaml $Y; outputs $EA)"
for s in 9 10 12 12r; do [ -e $ST.s$s.cids.part ] && { echo "[$(ts)] $camp $run: partial step-$s submission record, stop"; exit 4; }; done
if ! done_ s9; then
  DG_B=$B $SR/depth_gate.sh $camp $run $DP || { echo "[$(ts)] $camp $run: the depth gate failed; stop"; exit 7; }
  S9CPU=$(cat $B/s9cpu 2>/dev/null || echo 1); S9MEM=$(cat $B/s9mem 2>/dev/null || echo 4000)  # read again after the gate: the wait can be long
  echo "[$(ts)] $camp $run step9 (pool, one job per board combination)"
  qwait 40000
  nfswait 190
  [ -s $ST.s9.cids ] || nice -n 19 python $SR/submit_reshape_lpc.py --pipeline $P -d $EIN -o $EA/tracks -c $Y -r $run \
    --condor_tag s9_$run --request_cpus $S9CPU --request_memory $S9MEM --dryrun > $L/s9_${run}_dryrun.txt 2>&1 \
    || { echo "[$(ts)] $camp $run step9: the submit dry run failed (see logs/s9_${run}_dryrun.txt); stop"; exit 6; }
  if ! stage 9 4 ${NB}_s9_$run $L/s9_${run}_dryrun.txt; then
    echo "[$(ts)] $camp $run step9 FAILED (job output in condor_logs/reshape/s9_$run/; before a rerun remove the partial output in $EA/tracks and state/$run.s9.cids); stop"; exit 6
  fi
  for d in $EA/tracks/*/; do echo "  $run step9 $(basename $d): $(ls $d/tracks | wc -l) track files"; done
  mark s9
  echo "[$(ts)] $camp $run step9 done"
fi
if ! done_ s10; then
  [ -n "$PILOT" ] || while [ ! -e $B/go10_$camp ]; do sleep 120; done
  # README defaults (raw-code TOA window 100-500, distance factor 3, no --convert-first); 250 track files per job
  [ -s $ST.s10.cids ] || python $S/submit_apply_tdc_cuts_lpc.py -d $ER/tracks -c $Y -r $run --batch_size 250 \
    --condor_tag s10_$run --dryrun > $L/s10_${run}_dryrun.txt 2>&1
  if ! stage 10 100 ${NB}_s10_$run $L/s10_${run}_dryrun.txt; then
    python $B/s10_retry.py $ST ${NB}_s10_$run sc || { echo "[$(ts)] $camp $run step10: failed jobs remain (see above); stop"; exit 5; }
  fi
  for d in $EA/tracks/*/; do echo "  $run step10 $(basename $d): $(ls $d/time 2>/dev/null | wc -l) time files"; done
  mark s10
  if [ -n "$PILOT" ]; then date "+%F %T" > $B/go10_$camp; echo "[$(ts)] $camp $run pilot passed step 10: go10_$camp written"; fi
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
  # --minimum_nevt 100 = bootstrap.py and quote_resolution default (the submit-script default is 1000)
  [ -s $ST.s12.cids ] || python $S/submit_bootstrap_lpc.py -d $ER/tracks -o $run --minimum_nevt 100 \
    --tracks_per_job $TPJ --condor_tag s12_$run --dryrun > $L/s12_${run}_dryrun.txt 2>&1
  echo "[$(ts)] $camp $run step12 tracks_per_job $TPJ"
  stage 12 150 ${NB}_s12_$run $L/s12_${run}_dryrun.txt || echo "[$(ts)] $camp $run step12: some jobs exited non-zero (see job logs); continuing"
  mark s12
fi
if ! done_ s12r && ! done_ s13; then
  # step 12r: rerun, one track per job, the tracks of step-12 jobs LPC removed at its 2-day limit (see the header)
  if [ ! -s $ST.s12r.cids ]; then
    # a rescue cluster can exist without a record here (the chain killed while gate_submit.sh ran, or gate_submit.sh
    # failing or killed after condor_submit, before its gate record): stop rather than submit the same tracks twice.
    # condor writes the submit event (000) into the cluster's job event log at submission.
    if pgrep -u $(id -u) -f "gate_su[b]mit\.sh ([^ ]*/)?condor_scripts/bootstrap/s12r_${run}/[^ ]* [0-9]+ ${NB}_s12_${run}_rescue" > /dev/null \
       || grep -qs "$C/condor_logs/bootstrap/s12r_${run}/" $B/gate/active/* $B/gate/done/* \
       || grep -rqs --include='*.log' '^000 (' $C/condor_logs/bootstrap/s12r_${run}/; then
      echo "[$(ts)] $camp $run step12r: a rescue cluster of this run exists or is being submitted, but state/$run.s12r.cids does not list it; stop (see gate/ and condor_logs/bootstrap/s12r_$run/)"; exit 8
    fi
    if [ -s $ST.s12.cids ]; then
      python3 $B/s12_rescue_build.py --chain-dir $C --run $run --cids $(cat $ST.s12.cids) > $L/s12r_${run}_build.txt 2>&1 \
        || { echo "[$(ts)] $camp $run step12r: the rescue build failed (see logs/s12r_${run}_build.txt); stop"; exit 8; }
    else
      echo "state/$run.s12.cids is missing or empty: step 12 submitted no cluster, nothing to rerun" > $L/s12r_${run}_build.txt
      : > $L/s12r_${run}_jdls.txt
    fi
  fi
  if [ -s $ST.s12r.cids ] || [ -s $L/s12r_${run}_jdls.txt ]; then
    echo "[$(ts)] $camp $run step12r: $(grep -c . $L/s12r_${run}_jdls.txt) rescue cluster(s), one track per job"
    stage 12r 400 ${NB}_s12_${run}_rescue $L/s12r_${run}_jdls.txt || echo "[$(ts)] $camp $run step12r: some rescue jobs did not exit 0 (see job logs); continuing"
  else
    echo "[$(ts)] $camp $run step12r: no track to rerun (see logs/s12r_${run}_build.txt)"
  fi
  mark s12r
fi
if ! done_ s13; then
  echo "[$(ts)] $camp $run step13"
  light python $P/core/fit_bootstrap_results.py -d bootstrap_$run -o final_$run > $L/s13_$run.txt 2>&1
  light python $P/utils/quote_resolution.py -i final_$run/resolution_table_*.csv -o final_$run/quote --label $run > $L/s13b_$run.txt 2>&1
  mark s13
  echo "[$(ts)] $camp $run step13 done: step-9/10 intermediates in $EA/tracks may now be removed"
fi
echo "[$(ts)] $camp $run chain done"
