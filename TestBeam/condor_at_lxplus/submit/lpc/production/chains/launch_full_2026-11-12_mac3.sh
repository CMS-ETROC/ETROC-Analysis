#!/bin/bash
# Full-statistics reruns of steps 9-13 (user approval 2026-11-12): CE runs 12-15, 17-20, 25-31 and the 23 suitcase
# runs, tracks_per_job 20 (the value the CE run16 full result used), default 100 bootstrap outputs.
# usage: launch_full_2026-11-12_mac3.sh move|launch
#  move:   every state file of each listed run -> chain/<camp>/state/stale_2026-11-12/, and final_<run>, bootstrap_<run>
#          -> chain/<camp>/stale_2026-11-12/ (their step-9/10 outputs on EOS were removed on or after 2026-11-02, so
#          those markers are false). mv only, never overwriting.
#  launch: private ticket copy, memguard, go12_<campaign>_<run> for each suitcase run (the release of its
#          full-statistics step 12, as sc_start.sh wrote it for the control), state/<run>.launched, and one detached
#          chain.sh per run (step 9 serialized by local.lock). A run that still has state files is not launched.
#          Run it in the foreground of the ssh session that holds the ticket (the chains detach themselves).
B=/uscms_data/d3/murtazas/bias_scans_mac3
TPJ=20
CE="run12 run13 run14 run15 run17 run18 run19 run20 run25 run26 run27 run28 run29 run30 run31"
SC="run8 run11 run15 run19 run23 run27 run31 run36 run40 run46 run50 run54 run58 run62 run66 run70 run74 run80 run85 run89 run93 run97 run98"
LOG=$B/chain/launch_full_2026-11-12.txt
ts() { date '+%F %T'; }
runs_of() { [ $1 = cern_oct2025_ce ] && echo $CE || echo $SC; }
case $1 in
move)
  for camp in cern_oct2025_ce cern_oct2025_suitcase; do
    C=$B/chain/$camp
    mkdir -p $C/state/stale_2026-11-12 $C/stale_2026-11-12
    for run in $(runs_of $camp); do
      n=0
      for f in $C/state/$run.*; do [ -e "$f" ] || continue; mv -n "$f" $C/state/stale_2026-11-12/ && n=$((n + 1)); done
      d=""
      for x in final_$run bootstrap_$run; do [ -e $C/$x ] && mv -n $C/$x $C/stale_2026-11-12/ && d="$d $x"; done
      echo "[$(ts)] move $camp $run: $n state file(s);${d:- no dirs}" | tee -a $LOG
    done
  done ;;
launch)
  cp ${KRB5CCNAME#FILE:} /tmp/krb5cc_58548_mac3 && chmod 600 /tmp/krb5cc_58548_mac3 || { echo "ticket copy failed"; exit 1; }
  export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3
  export X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
  echo "[$(ts)] launch on $(hostname): tracks_per_job $TPJ" | tee -a $LOG
  pgrep -u $USER -f memguard_mac3.sh >/dev/null || { setsid nohup $B/memguard_mac3.sh > /dev/null 2>&1 < /dev/null &
    echo "[$(ts)] memguard_mac3 started (pid $!)" | tee -a $LOG; }
  for camp in cern_oct2025_ce cern_oct2025_suitcase; do
    C=$B/chain/$camp; mkdir -p $C/state $C/logs
    for run in $(runs_of $camp); do
      if ls $C/state/$run.* >/dev/null 2>&1; then echo "[$(ts)] $camp $run: state files present, not launched" | tee -a $LOG; continue; fi
      if [ $camp = cern_oct2025_suitcase ]; then date '+%F %T' > $B/go12_${camp}_$run; fi
      date '+%F %T' > $C/state/$run.launched
      setsid nohup $B/chain.sh $camp $run $TPJ >> $C/logs/chain_$run.txt 2>&1 < /dev/null &
      echo "[$(ts)] $camp $run chain launched (pid $!, tracks_per_job $TPJ)" | tee -a $LOG
      sleep 2
    done
  done
  echo "[$(ts)] launch done" | tee -a $LOG ;;
*) echo "usage: $0 move|launch"; exit 2 ;;
esac
