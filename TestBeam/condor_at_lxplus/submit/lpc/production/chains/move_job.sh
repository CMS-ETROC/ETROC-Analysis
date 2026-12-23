#!/bin/bash
# Move one step-12 job of this chain off a slow worker node: hold it, add "not on <node>" to its Requirements,
# release it (it restarts from the beginning elsewhere). Hold and release write no terminate/abort event, so the chain's
# wait on the cluster is unaffected. Logged in chain/moves.txt. usage: move_job.sh <schedd> <cluster.proc> <node>
# 2026-11-03 10:35 fix: the Requirements expression is read raw from `condor_q -l` (the first version read it with -af,
# which prints the evaluated value "undefined", and wrote "(undefined) && ..." into job 86339170.27).
B=/uscms_data/d3/murtazas/bias_scans_mac3; L=$B/chain/moves.txt
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3
s=$1; j=$2; node=$3
ul=$(/bin/sh /usr/local/bin/condor_q -name $s $j -af UserLog)
case $ul in $B/*) ;; *) echo "job $j UserLog '$ul' is not under $B; stop"; exit 2 ;; esac
req=$(/bin/sh /usr/local/bin/condor_q -name $s $j -l | sed -n 's/^Requirements = //p')
case $req in *undefined*|"") echo "Requirements of $j unreadable or broken: '$req'; stop"; exit 3 ;; esac
new="($req) && (TARGET.Machine =!= \"$node\")"
condor_hold -name $s $j && condor_qedit -name $s $j Requirements "$new" && condor_release -name $s $j
rc=$?
echo "[$(date '+%F %T')] $s $j moved off $node (hold, Requirements += Machine =!= $node, release): rc $rc; Requirements now: $(/bin/sh /usr/local/bin/condor_q -name $s $j -l | sed -n 's/^Requirements = //p')" | tee -a $L
