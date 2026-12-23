#!/bin/bash
# Start the pilot chain (first argument: "<campaign> <run>"), the memory guard and, unless "nofeeder"
# is given, the feeder. usage: master.sh "<campaign> <run>" [nofeeder]
B=/uscms_data/d3/murtazas/bias_scans_mac3
mkdir -p $B/chain
# private copy of the session's Kerberos ticket so EOS FUSE and condor keep working after logout
cp ${KRB5CCNAME#FILE:} /tmp/krb5cc_58548_mac3 && chmod 600 /tmp/krb5cc_58548_mac3
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3
export X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
echo "[$(date '+%F %T')] master start on $(hostname): pilot=[$1] $2"
pgrep -u $USER -f memguard_mac3.sh >/dev/null || { setsid nohup $B/memguard_mac3.sh > /dev/null 2>&1 < /dev/null & }
set -- $1 $2
camp=$1; run=$2; extra=$3
mkdir -p $B/chain/$camp/state $B/chain/$camp/logs
date '+%F %T' > $B/chain/$camp/state/$run.launched
setsid nohup $B/chain.sh $camp $run 20 pilot >> $B/chain/$camp/logs/chain_$run.txt 2>&1 < /dev/null &
[ "$extra" = nofeeder ] || { pgrep -u $USER -f bias_scans_mac3/feeder.sh >/dev/null || { setsid nohup $B/feeder.sh > /dev/null 2>&1 < /dev/null & }; }
echo "[$(date '+%F %T')] master: launched"
