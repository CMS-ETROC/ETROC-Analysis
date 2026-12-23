#!/bin/bash
# relaunch_c10.sh <campaign> runNN [runNN ...] (2026-11-24): start chain_c10.sh for runs of a bias_scans_mac3 campaign
# that have no chain process (chain.sh, chain_c9.sh or chain_c10.sh), are not quoted (no state/<run>.s13.done) and have no
# partial submission record (state/<run>.s*.cids.part: resolve those by hand first). Each chain resumes from its state
# markers, with tracks_per_job 5 like every mac3 chain. Replaces relaunch_sc_2026-11-23.sh and relaunch_ce25_31.sh
# (moved to retired/), which started chain_c9.sh and did not see chain_c10.sh processes. CE run31 stays on chain_c9.sh
# while its hand rescue (rescue_watch_2026-11-24.sh) runs: this script refuses it.
# On cmslpc363, with a valid mac3 ticket.
set -u
[ "$(hostname)" = cmslpc363.fnal.gov ] || { echo "WRONG NODE"; exit 1; }
camp=${1:-}; [ $# -gt 0 ] && shift
case $camp in cern_oct2025_ce|cern_oct2025_suitcase) ;; *) echo "usage: relaunch_c10.sh cern_oct2025_ce|cern_oct2025_suitcase runNN ..."; exit 1 ;; esac
[ $# -gt 0 ] || { echo "no run given"; exit 1; }
B=/uscms_data/d3/murtazas/bias_scans_mac3; C=$B/chain/$camp
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3
klist -s || { echo "mac3 ticket not valid: forward first"; exit 1; }
for f in chain_c10.sh gate_submit.sh wait_clusters.sh; do [ -x $B/$f ] || { echo "$B/$f missing or not executable"; exit 1; }; done
for r in "$@"; do
  [ "$camp $r" = "cern_oct2025_ce run31" ] && { echo "refused: CE run31 stays on chain_c9.sh while its hand rescue runs"; continue; }
  if pgrep -u murtazas -f "bias_scans_mac3/c[h]ain(_c9|_c10)?\.sh $camp $r( |\$)" > /dev/null; then echo "chain already there: $r"; continue; fi
  [ -e $C/state/$r.s13.done ] && { echo "already quoted: $r"; continue; }
  part=$(ls $C/state/$r.s*.cids.part 2>/dev/null | tr '\n' ' ')
  [ -z "$part" ] || { echo "not relaunched, partial submission record (resolve by hand): $r: $part"; continue; }
  echo "[$(date '+%F %T')] $camp $r: no chain process; relaunched on chain_c10.sh (relaunch_c10.sh). It resumes from its state markers." >> $C/logs/chain_$r.txt
  setsid nohup $B/chain_c10.sh $camp $r 5 >> $C/logs/chain_$r.txt 2>&1 < /dev/null &
  echo "launched $r (pid $!)"
done
