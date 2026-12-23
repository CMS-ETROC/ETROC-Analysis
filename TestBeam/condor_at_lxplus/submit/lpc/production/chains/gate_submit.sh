#!/bin/bash
# Submit one generated condor JDL (from a submit script's --dryrun) with max_materialize = K,
# once this task's budget allows: sum over this task's open clusters of min(K_i, N_i - ended_i)
# plus min(K, N) <= CAP. ended_i = terminate/abort events in the cluster's own job event log
# (no schedd query). CE submissions (PRIO=ce) go first: a suitcase submission (PRIO=sc) waits while a
# CE submission is waiting. Prints "<cluster> <njobs>". Run from the directory the JDL's relative
# paths refer to (the chain directory).
# EOS file quota (coordinator rule, 2026-11-02 22:45): a submission is also held while the EOS user quota has fewer
# than MINFREE (30,000) free files (eosfree.sh; a failed query counts as 0). Waits are noted in gate/quota_wait.txt.
# Step-12 submissions (JobBatchName *_s12_*) skip this hold (refinement 2026-11-02 ~23:00): the bootstrap writes
# nothing to EOS, its outputs come back to the submit directory.
# 2026-11-24 (with chain_c10.sh):
#  - Before each submission attempt it waits for a valid Kerberos ticket (klist -s on $KRB5CCNAME; condor_submit fails
#    without one, and a failed submission stops the chain), with one line on stderr, which the chain writes to its log.
#    A CE submission marks itself pending (which holds back suitcase submissions) only while its ticket is valid.
#  - Step-12 and step-12r clusters (names *_s12*) avoid the worker nodes listed in $D/badhosts (one name per line,
#    re-read at each submission; empty or absent = no exclusion): every step-12 job LPC removed at its 2-day limit up
#    to 2026-11-24 had run on one of six nodes (40 of 40 removals; 107 nodes ran these jobs). Not applied, with a note,
#    to a JDL that sets its own requirements.
#  - Rescue clusters (names *_rescue) are removed after 12 h of running (periodic_remove): a one-track job takes minutes
#    to under 2 h, so one stuck on a slow node holds the run's quote 12 h instead of 2 days.
# usage: PRIO=ce|sc gate_submit.sh <jdl> <K> <JobBatchName>
set -eo pipefail
jdl=$1; K=$2; name=$3
# 2026-11-12: JobPrio by step. Steps 9 and 10 (a few short jobs that move a run on) 20, step 12 10, the level the
# June and May drivers already use, so this account's step-12 jobs start in the order they were queued. Own jobs only.
# 2026-11-24: step-12r rescue clusters (names end in _rescue: the tracks of step-12 jobs LPC removed at its 2-day limit,
# which the run's quote waits for) also get 20, so they start ahead of the step-12 jobs other runs have queued.
JP=10; case $name in *_s9_*|*_s10_*|*_rescue) JP=20 ;; esac
CAP=${CAP:-2000}; PRIO=${PRIO:-ce}; MINFREE=${MINFREE:-30000}; qnote=0
# 2026-11-12: runtime knobs, plain integer files in the driver directory. k12 replaces K for step-12 clusters (the
# bootstrap jobs of a run are then all queued at once); cap replaces the budget and is re-read at every poll.
D=/uscms_data/d3/murtazas/bias_scans_mac3
knob() { local v; v=$(cat $D/$1 2>/dev/null || true); case "$v" in ""|*[!0-9]*) return 1 ;; esac; echo "$v"; }
case $name in *_s12*) K=$(knob k12 || echo $K) ;; esac
QHOLD=1; case $name in *_s12_*) QHOLD=0 ;; esac
G=/uscms_data/d3/murtazas/bias_scans_mac3/gate
mkdir -p $G/active $G/done $G/pending
export X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
q=$(grep -i '^queue' $jdl | tail -1)
if echo "$q" | grep -qi ' from '; then
  lf=$(echo "$q" | sed 's/.* from //I' | tr -d ' ')
  N=$(grep -c . $lf)
else
  N=$(echo "$q" | awk '{print $2}')
fi
lg=$(grep -i '^log ' $jdl | sed 's/^[^=]*=\s*//' | tr -d ' ')
case $lg in /*) ;; *) lg=$PWD/$lg ;; esac
mkdir -p $(dirname $lg)
idir=$(grep -i '^initialdir' $jdl | sed 's/^[^=]*=\s*//' | tr -d ' ' || true)
[ -n "$idir" ] && mkdir -p $idir
extra=()
case $name in *_s12*)
  bh=$(grep -oE '^[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$' $D/badhosts 2>/dev/null | paste -sd, - || true)
  if [ -n "$bh" ]; then
    if grep -qiE '^[[:space:]]*requirements[[:space:]]*=' $jdl; then
      echo "[$(date '+%F %T')] gate_submit $jdl: the JDL sets its own requirements; the badhosts exclusion is not added" >&2
    else
      extra+=(-a "requirements = !stringListMember(Machine, \"$bh\")")
    fi
  fi ;;
esac
case $name in *_rescue) extra+=(-a "periodic_remove = (JobStatus == 2) && ((time() - EnteredCurrentStatus) > 43200)") ;; esac
knote=0
# 2026-12-01: first come, first served for long waits. The budget test below admits whichever waiting submission fits
# first, which as room frees is the smallest: on Nov 30-Dec 1 five step-12 submissions of 104-113 jobs waited 17 h while
# later ones of 99-103 jobs got in. So a submission now waits while an older step-12 submission of this gate (name
# *_s12*, which the EOS file hold never stops) has been waiting more than FAIR_AGE seconds. Submissions are compared by
# process elapsed time (ps etimes, this node: every driver of this gate runs on cmslpc363). A copy of the script started
# before this change does not yield, but it is older than every submission that does.
FAIR_AGE=${FAIR_AGE:-1800}; fnote=0
older_s12() {  # prints the number of live step-12 submissions of this gate older than this one and older than FAIR_AGE
  local mine
  mine=$(ps -o etimes= -p $$ | tr -d ' ')
  ps -u "$(id -u)" -o pid=,etimes=,args= | awk -v me=$$ -v mine="${mine:-0}" -v g="$D/gate_submit.sh" -v age="$FAIR_AGE" \
    '$1 != me && $3 ~ /bash$/ && $4 == g && $NF ~ /_s12/ && $2 > mine && $2 > age {n++} END {print n+0}'
}
pend=$G/pending/$$
exec 9>$G/lock
while true; do
  if ! klist -s 2>/dev/null; then
    # not pending while it cannot submit: a CE submission waiting for its own ticket must not hold back suitcase ones
    [ ! -e $pend ] || mv -f $pend $G/done/kwait_pend_$$
    [ $knote -eq 1 ] || echo "[$(date '+%F %T')] gate_submit $jdl: no valid Kerberos ticket in ${KRB5CCNAME:-the default cache}; waiting (checks every 10 min)" >&2
    knote=1; sleep 600; continue
  fi
  if [ "$(older_s12)" -gt 0 ]; then
    [ $fnote -eq 1 ] || echo "[$(date '+%F %T')] gate_submit $jdl: waiting behind an older step-12 submission (first come, first served after $FAIR_AGE s)" >&2
    fnote=1; sleep 60; continue
  fi
  [ $fnote -eq 0 ] || { echo "[$(date '+%F %T')] gate_submit $jdl: no older step-12 submission waiting; back in the budget queue" >&2; fnote=0; }
  [ $knote -eq 0 ] || { echo "[$(date '+%F %T')] gate_submit $jdl: ticket valid again" >&2; knote=0; }
  [ $PRIO = ce ] && [ ! -e $pend ] && touch $pend
  flock -x 9
  used=0
  for f in $G/active/*; do
    [ -e "$f" ] || continue
    read cid k n log < $f
    d=$(grep -c "^00[59] ($cid\." "$log" 2>/dev/null || true)
    rem=$((n - d))
    if [ $rem -le 0 ]; then mv $f $G/done/; continue; fi
    used=$((used + (rem < k ? rem : k)))
  done
  CAP=$(knob cap || echo $CAP)
  need=$((N < K ? N : K))
  blocked=0
  if [ $PRIO = sc ]; then
    for p in $G/pending/*; do [ -e "$p" ] && kill -0 ${p##*/} 2>/dev/null && blocked=1; done
  fi
  if [ $blocked -eq 0 ] && [ $((used + need)) -le $CAP ]; then
    free=$([ $QHOLD -eq 1 ] && /uscms_data/d3/murtazas/bias_scans_mac3/eosfree.sh || echo $MINFREE)
    if [ "$free" -lt $MINFREE ]; then
      [ $qnote -eq 1 ] || echo "[$(date '+%F %T')] holding $jdl: EOS user quota has $free free files (< $MINFREE)" >> $G/quota_wait.txt
      qnote=1; flock -u 9; sleep 300; continue
    fi
    [ $qnote -eq 0 ] || echo "[$(date '+%F %T')] releasing $jdl: $free free files" >> $G/quota_wait.txt
    out=$(/bin/sh $(which condor_submit) -a "max_materialize = $K" -a "priority = $JP" -a "JobBatchName = \"$name\"" "${extra[@]}" $jdl 2>&1) || true
    cid=$(echo "$out" | sed -n 's/.*submitted to cluster \([0-9]*\)\..*/\1/p' | tail -1)
    if [ -z "$cid" ]; then echo "SUBMIT FAILED $jdl: $out" >&2; [ -e $pend ] && mv $pend $G/done/failed_pend_$$; flock -u 9; exit 2; fi
    echo "$cid $K $N $lg" > $G/active/$cid
    [ -e $pend ] && mv $pend $G/done/pend_$$
    flock -u 9
    echo "$cid $N"
    exit 0
  fi
  flock -u 9
  sleep 60
done
# 2026-11-12 10:4x CST: default budget raised from 290 to 2000 (user: both batch pools open to this work for now).
