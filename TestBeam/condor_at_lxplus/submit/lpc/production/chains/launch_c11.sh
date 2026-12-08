#!/bin/bash
# launch_c11.sh <campaign> <run_key> [pilot] (2026-11-30): start chain_c11.sh for one run, detached, on cmslpc363 only,
# appending to chain/<campaign>/logs/chain_<run>.txt; tracks_per_job is left empty, so the chain reads $B/tpj.
# Refuses when a chain of that campaign and run is already alive, when a non-pilot run's campaign has no go10_<campaign>
# yet, when the x509 proxy ends within 2 days, or when the driver's Kerberos cache has no valid ticket.
set -e
B=/uscms_data/d3/murtazas/bias_scans_mac3
case "$(hostname -s)" in cmslpc363) ;; *) echo "launch_c11.sh runs on cmslpc363 only"; exit 1 ;; esac
camp=${1:?usage: launch_c11.sh <campaign> <run_key> [pilot]}; run=${2:?usage: launch_c11.sh <campaign> <run_key> [pilot]}; pilot=${3:-}
case "$pilot" in ""|pilot) ;; *) echo "third argument must be 'pilot' or absent"; exit 1 ;; esac
# a non-pilot run that passed step 9 would hold a depth slot while it waits for go10_<campaign> (review 2026-11-30)
[ -n "$pilot" ] || [ -e $B/go10_$camp ] || { echo "$camp: go10_$camp absent; launch the pilot first and wait for it to pass step 10"; exit 1; }
openssl x509 -checkend 172800 -noout -in /uscms_data/d3/murtazas/x509_proxy.pem > /dev/null || { echo "the x509 proxy ends within 2 days; the user renews it first"; exit 1; }
if pgrep -u $(id -u) -f "bias_scans_mac3/chain(_c9|_c10|_c11)?\.sh $camp $run( |\$)" > /dev/null; then echo "$camp $run: a chain is already alive"; exit 1; fi
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3
klist -s || { echo "no valid Kerberos ticket in $KRB5CCNAME"; exit 1; }
C=$B/chain/$camp; mkdir -p $C/logs; cd $C
setsid nohup $B/chain_c11.sh $camp $run "" $pilot >> $C/logs/chain_$run.txt 2>&1 < /dev/null &
echo "$camp $run: chain_c11.sh pid $!${pilot:+ (pilot)}"
