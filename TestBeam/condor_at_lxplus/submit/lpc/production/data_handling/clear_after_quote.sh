#!/bin/bash
# 2026-11-12, user: "Yes, remove after quote". Every 10 min: for each full-statistics run of the mac3 (CE, suitcase)
# and mac2 (June) drivers whose step 13 is done (state/<run>.s13.done) and whose quote exists (final_<run>/quote*),
# clear that run's own step-9/10 parquet files under <campaign>_steps/<run>/tracks, file by file (eos console batch,
# as the mac4 chain cleanup does), then its emptied directories. Logs every run with its counts. Touches nothing else.
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3 X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem EOS_MGM_URL=root://cmseos.fnal.gov
L=/uscms_data/d3/murtazas/gallery/clear_after_quote.log
E=/eos/uscms/store/user/murtazas/bias_scans_2026-11
while true; do
  for spec in mac3:cern_oct2025_ce mac3:cern_oct2025_suitcase mac2:cern_jun2026; do
    d=${spec%%:*}; c=${spec#*:}; C=/uscms_data/d3/murtazas/bias_scans_$d/chain/$c
    for f in $C/state/run*.s13.done; do
      [ -e "$f" ] || continue
      r=$(basename $f .s13.done); case $r in *_sub) continue;; esac
      ls -d $C/final_$r/quote* > /dev/null 2>&1 || continue
      T=$E/${c}_steps/$r/tracks
      [ -d $T ] || continue
      n=$(find $T -type f -name "*.parquet" | wc -l)
      [ "$n" -gt 0 ] && find $T -type f -name "*.parquet" | sed "s|^|rm |" | eos > /dev/null 2>&1
      left=$(find $T -type f | wc -l)
      [ "$left" -eq 0 ] && find $T -depth -type d | sed "s|^|rmdir |" | eos > /dev/null 2>&1
      echo "[$(date "+%F %T")] $c $r: cleared $((n - left)) of $n step-9/10 files in $T, $left files left" >> $L
    done
  done
  sleep 600
done
