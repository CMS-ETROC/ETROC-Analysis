#!/bin/bash
# Suitcase under the subset recipe, started once the CE subset runs have all finished step 9 (so the serial step 9
# does CE first): the control run97 at full statistics (chain.sh, 5 tracks per job) and the subset runs in order
# (seq_sub.sh, 20 tracks per job). The control's step 12 is released (go12 file) once the last distinct-bias subset
# run (run85) has recorded its step-12 clusters. usage: sc_start.sh
B=/uscms_data/d3/murtazas/bias_scans_mac3; SL=$B/chain/sequencer.txt
CE=$B/chain/cern_oct2025_ce/state; SC=$B/chain/cern_oct2025_suitcase
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3 X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
echo "[$(date '+%F %T')] sc_start waiting for the CE subset step 9" >> $SL
until grep -q "seq_sub cern_oct2025_ce: all launched" $SL && [ -e $CE/run17_sub.s9.done ]; do sleep 60; done
setsid nohup $B/chain.sh cern_oct2025_suitcase run97 5 >> $SC/logs/chain_run97.txt 2>&1 < /dev/null &
echo "[$(date '+%F %T')] cern_oct2025_suitcase run97 (control, full statistics, 5 tracks per job) launched (pid $!)" >> $SL
setsid nohup $B/seq_sub.sh cern_oct2025_suitcase 20 "run8:5 run58:5 run36:6 run93:5 run19:5 run74:5 run50:6 run62:5 run11:5 run89:5 run15:5 run80:5 run46:5 run66:5 run54:5 run85:5 run23:5 run27:5 run31:5 run40:6 run70:5 run97:5 run98:5" > /dev/null 2>&1 < /dev/null &
until [ -s $SC/state/run85_sub.s12.cids ]; do sleep 60; done
date '+%F %T' > $B/go12_cern_oct2025_suitcase_run97
echo "[$(date '+%F %T')] go12 written for the suitcase control run97" >> $SL
