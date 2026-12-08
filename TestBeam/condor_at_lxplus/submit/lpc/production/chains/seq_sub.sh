#!/bin/bash
# Launch chain_sub.sh for the listed runs in order: the next run starts once the previous one has finished step 9
# (state/<run>_sub.s9.done) or its chain has ended; each run's step 12 also waits for the previous run's step-12
# clusters (chain_sub.sh <prev>). usage: seq_sub.sh <campaign> <tracks_per_job> "<run>:<k> <run>:<k> ..." [first prev]
B=/uscms_data/d3/murtazas/bias_scans_mac3
camp=$1; tpj=$2; list=$3
C=$B/chain/$camp; SL=$B/chain/sequencer.txt; prev=${4:-none}
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3 X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
echo "[$(date '+%F %T')] seq_sub start on $(hostname): $camp tpj=$tpj order=[$list]" >> $SL
for rk in $list; do
  run=${rk%%:*}; k=${rk##*:}
  setsid nohup $B/chain_sub.sh $camp $run $k $tpj $prev >> $C/logs/chain_${run}_sub.txt 2>&1 < /dev/null &
  pid=$!
  echo "[$(date '+%F %T')] $camp ${run}_sub launched (pid $pid, k=$k, tracks_per_job $tpj, step 12 after $prev)" >> $SL
  while [ ! -e $C/state/${run}_sub.s9.done ] && kill -0 $pid 2>/dev/null; do sleep 30; done
  prev=$run
done
echo "[$(date '+%F %T')] seq_sub $camp: all launched" >> $SL
