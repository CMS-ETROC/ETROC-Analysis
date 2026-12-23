#!/bin/bash
# Launch chain.sh <campaign> <run> <tracks_per_job> for the listed runs one at a time, in the given order: the
# next run starts once the previous one has recorded all its step-12 clusters (state/<run>.s12.cids) or its chain
# process has ended. Orders the step-12 submissions through the shared job budget.
# usage: sequencer.sh <campaign> <tracks_per_job> "<run> <run> ..."
B=/uscms_data/d3/murtazas/bias_scans_mac3
camp=$1; tpj=$2; runs=$3
C=$B/chain/$camp; SL=$B/chain/sequencer.txt
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3 X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
echo "[$(date '+%F %T')] sequencer start on $(hostname): $camp tpj=$tpj order=[$runs]" >> $SL
for run in $runs; do
  setsid nohup $B/chain.sh $camp $run $tpj >> $C/logs/chain_$run.txt 2>&1 < /dev/null &
  pid=$!
  echo "[$(date '+%F %T')] $camp $run chain relaunched (pid $pid, tracks_per_job $tpj)" >> $SL
  while [ ! -s $C/state/$run.s12.cids ] && kill -0 $pid 2>/dev/null; do sleep 60; done
  echo "[$(date '+%F %T')] $camp $run step-12 clusters recorded: $(cat $C/state/$run.s12.cids 2>/dev/null | tr '\n' ' ')" >> $SL
done
echo "[$(date '+%F %T')] sequencer done" >> $SL
