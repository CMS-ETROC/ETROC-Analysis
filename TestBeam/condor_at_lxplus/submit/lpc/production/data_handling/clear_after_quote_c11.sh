#!/bin/bash
# 2026-11-30, for the chain_c11.sh runs. Same rule and method as clear_after_quote.sh (user 2026-11-12: "Yes, remove after
# quote"): every 10 min, for each run of the mac3 driver whose step 13 is done (state/<run>.s13.done) and whose quote
# exists (final_<run>/quote*), clear that run's own step-9/10 parquet files under bias_scans_2026-11/c11/<campaign>/<run>/
# tracks, file by file (eos console batch), then its emptied directories. Runs of chain_c10.sh and older have no folder
# there and are skipped. Logs every run with its counts. Touches nothing else.
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3 X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem EOS_MGM_URL=root://cmseos.fnal.gov
L=/uscms_data/d3/murtazas/gallery/clear_after_quote_c11.log
E=/eos/uscms/store/user/murtazas/bias_scans_2026-11/c11
B=/uscms_data/d3/murtazas/bias_scans_mac3
while true; do
  for f in $B/chain/*/state/run*.s13.done; do
    [ -e "$f" ] || continue
    r=$(basename $f .s13.done); case $r in *_sub*) continue ;; esac
    c=${f%/state/*}; c=${c##*/}
    ls -d $B/chain/$c/final_$r/quote* > /dev/null 2>&1 || continue
    T=$E/$c/$r/tracks
    [ -d $T ] || continue
    n=$(find $T -type f -name "*.parquet" | wc -l)
    [ "$n" -gt 0 ] && find $T -type f -name "*.parquet" | sed "s|^|rm |" | eos > /dev/null 2>&1
    left=$(find $T -type f | wc -l)
    [ "$left" -eq 0 ] && find $T -depth -type d | sed "s|^|rmdir |" | eos > /dev/null 2>&1
    echo "[$(date "+%F %T")] $c $r: cleared $((n - left)) of $n step-9/10 files in $T, $left files left" >> $L
  done
  sleep 600
done
