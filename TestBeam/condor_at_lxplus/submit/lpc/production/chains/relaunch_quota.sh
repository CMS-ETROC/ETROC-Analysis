#!/bin/bash
# After the EOS file-quota stop (2026-11-02 22:40): restart the CE subset chains waiting on step 10 with the updated
# chain_sub.sh (step-10 quota retry), continue the CE subset sequence from run14, and restart the suitcase starter.
B=/uscms_data/d3/murtazas/bias_scans_mac3; C=$B/chain/cern_oct2025_ce; SL=$B/chain/sequencer.txt
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3 X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
kill -TERM -451307 -456582 -460901 -463533 -465901 2>/dev/null; sleep 5
echo "[$(date "+%F %T")] EOS file quota: drivers stopped at 22:40; restarting the CE subset chains run16 run12 run20 run15 run18 (waiting on step 10) with the step-10 quota retry" >> $SL
p=none
for r in run16:4 run12:3 run20:2 run15:2 run18:4; do
  run=${r%%:*}; k=${r##*:}
  setsid nohup $B/chain_sub.sh cern_oct2025_ce $run $k 20 $p >> $C/logs/chain_${run}_sub.txt 2>&1 < /dev/null &
  echo "[$(date "+%F %T")] cern_oct2025_ce ${run}_sub restarted (pid $!, k=$k, step 12 after $p)" >> $SL
  p=$run
done
setsid nohup $B/seq_sub.sh cern_oct2025_ce 20 "run14:2 run19:2 run13:2 run17:3" run18 > /dev/null 2>&1 < /dev/null &
setsid nohup $B/sc_start.sh > /dev/null 2>&1 < /dev/null &
echo "[$(date "+%F %T")] sc_start restarted (pid $!)" >> $SL
