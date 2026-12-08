#!/bin/bash
# restart_c10_2026-11-24.sh: move CERN Oct 2025 suitcase chains from chain_c9.sh to chain_c10.sh (which adds step 12r)
# while they wait in step 12. A chain qualifies only when it is exactly "chain_c9.sh cern_oct2025_suitcase <run> 5", its
# one child is wait_clusters.sh on exactly the clusters in state/<run>.s12.cids, and state/<run>.s12.done is absent.
# Then: SIGKILL the chain first (a chain that saw its waiter die would take the failure path into step 13), start
# chain_c10.sh with the same arguments at once, then stop the old waiter. The new chain resumes from its state markers
# and waits on the same clusters. Each restarted run is checked about a minute later: one chain_c10.sh process whose one
# child is wait_clusters.sh on the same clusters ("verified"), else "CHECK" (look at logs/chain_<run>.txt).
# A chain still submitting step 12 (its child is gate_submit.sh, or a command-substitution subshell running it) is
# "notyet"; with --wait the script checks those again every 10 minutes until none is left (at most 3 days). Runs that end
# as "skip" are not retried; the last line lists them. --dry only reports.
# Run it detached on cmslpc363 (setsid nohup ... > log 2>&1 < /dev/null &), so a dropped ssh cannot stop it between a
# kill and a launch.
# usage: restart_c10_2026-11-24.sh [--dry] [--wait] runNN [runNN ...]
set -u
[ "$(hostname)" = cmslpc363.fnal.gov ] || { echo "WRONG NODE"; exit 1; }
B=/uscms_data/d3/murtazas/bias_scans_mac3; camp=cern_oct2025_suitcase; C=$B/chain/$camp
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3
DRY=0; WAIT=0
while :; do case "${1:-}" in --dry) DRY=1; shift ;; --wait) WAIT=1; shift ;; *) break ;; esac; done
[ $# -gt 0 ] || { echo "no run given"; exit 1; }
[ $DRY -eq 1 ] || { [ -x $B/chain_c10.sh ] && [ -s $B/s12_rescue_build.py ] && [ -x $B/gate_submit.sh ] && [ -x $B/wait_clusters.sh ]; } \
  || { echo "chain_c10.sh, s12_rescue_build.py, gate_submit.sh or wait_clusters.sh missing or not executable"; exit 1; }
ts() { date '+%F %T'; }
roots() {  # roots <run>: pids of the run's chain processes whose parent is not a chain (a command-substitution subshell
           # carries its parent's command line)
  local q pp out=""
  for q in $(pgrep -u murtazas -f "bias_scans_mac3/c[h]ain(_c9|_c10)?\.sh $camp $1( |\$)"); do
    pp=$(ps -o ppid= -p $q | tr -d ' ')
    tr '\0' ' ' < /proc/$pp/cmdline 2>/dev/null | grep -qE "bias_scans_mac3/chain(_c9|_c10)?\.sh $camp $1 " || out="$out $q"
  done
  echo $out
}
waiter_ok() {  # waiter_ok <chain pid> <run>: prints the waiter pid if the chain's one child waits on exactly s12.cids
  local kids w wargs
  kids=$(pgrep -P $1 | tr '\n' ' '); set -- $kids $2
  [ $# -eq 2 ] || return 1
  w=$1; wargs=$(tr '\0' ' ' < /proc/$w/cmdline 2>/dev/null)
  case "$wargs" in "/bin/bash $B/wait_clusters.sh "*) ;; *) return 1 ;; esac
  [ "$(echo ${wargs#/bin/bash $B/wait_clusters.sh } | tr ' ' '\n' | grep . | sort)" = "$(grep . $C/state/$2.s12.cids | sort)" ] || return 1
  echo $w
}
one() {  # one <run>: prints one line starting with done|skip|notyet|would|restarted; restarts when the chain qualifies
  local r=$1 p args kids w wargs
  set -- $(roots $r)
  [ $# -eq 1 ] || { echo "skip $r: $# chain processes ($*)"; return; }
  p=$1; args=$(tr '\0' ' ' < /proc/$p/cmdline)
  [ "$args" = "/bin/bash $B/chain_c10.sh $camp $r 5 " ] && { echo "done $r: already on chain_c10.sh (pid $p)"; return; }
  [ "$args" = "/bin/bash $B/chain_c9.sh $camp $r 5 " ] || { echo "skip $r: chain $p is not 'chain_c9.sh $camp $r 5' ($args)"; return; }
  [ -e $C/state/$r.s12.done ] && { echo "skip $r: step 12 already marked done"; return; }
  kids=$(pgrep -P $p | tr '\n' ' '); set -- $kids
  [ $# -eq 1 ] || { echo "notyet $r: chain $p has children '$kids'"; return; }
  w=$1; wargs=$(tr '\0' ' ' < /proc/$w/cmdline)
  case "$wargs" in
    "/bin/bash $B/wait_clusters.sh "*) ;;
    *) echo "notyet $r: chain $p, child $w is '$(echo $wargs | cut -c1-90)'"; return ;;
  esac
  [ "$(echo ${wargs#/bin/bash $B/wait_clusters.sh } | tr ' ' '\n' | grep . | sort)" = "$(grep . $C/state/$r.s12.cids | sort)" ] \
    || { echo "skip $r: the waiter's clusters differ from state/$r.s12.cids"; return; }
  [ $DRY -eq 1 ] && { echo "would restart $r: chain $p, waiter $w"; return; }
  kill -9 $p || { echo "skip $r: kill -9 $p failed"; return; }
  setsid nohup $B/chain_c10.sh $camp $r 5 >> $C/logs/chain_$r.txt 2>&1 < /dev/null &
  local np=$!
  kill $w 2>/dev/null; sleep 2; kill -0 $w 2>/dev/null && kill -9 $w
  echo "[$(ts)] $camp $r: chain_c9.sh (pid $p) and its step-12 waiter (pid $w) stopped; restarted on chain_c10.sh (pid $np), which adds step 12r (before the quote, reruns the tracks of step-12 jobs the system removed, e.g. at LPC's 2-day limit, or that ended non-zero). It resumes from its state markers." >> $C/logs/chain_$r.txt
  echo "restarted $r: chain_c10.sh pid $np (was $p, waiter $w)"
}
left="$*"; skipped=""; n=0
while :; do
  if klist -s; then
    next=""; check=""
    for r in $left; do
      out=$(one $r); echo "[$(ts)] $out"
      case $out in notyet*) next="$next $r" ;; restarted*) check="$check $r" ;; skip*) skipped="$skipped $r" ;; esac
    done
    left=$next
    if [ -n "$check" ]; then
      sleep 60
      for r in $check; do
        set -- $(roots $r)
        if [ $# -eq 1 ] && [ "$(tr '\0' ' ' < /proc/$1/cmdline)" = "/bin/bash $B/chain_c10.sh $camp $r 5 " ] && w=$(waiter_ok $1 $r); then
          echo "[$(ts)] verified $r: chain_c10.sh pid $1 waits on state/$r.s12.cids (waiter $w)"
        else
          echo "[$(ts)] CHECK $r: no single chain_c10.sh process waiting on state/$r.s12.cids ($# chain processes: $*); see logs/chain_$r.txt"
          skipped="$skipped $r"
        fi
      done
    fi
  else
    echo "[$(ts)] the mac3 Kerberos ticket is not valid (forward one first): nothing done this round"
    [ $WAIT -eq 1 ] || exit 1
  fi
  [ -z "$left" ] && break
  [ $WAIT -eq 1 ] || break
  n=$((n + 1)); [ $n -gt 432 ] && { echo "[$(ts)] gave up waiting on:$left"; break; }
  sleep 600
done
echo "[$(ts)] finished; not restarted (skip or CHECK):${skipped:- none}; still waiting:${left:- none}"
