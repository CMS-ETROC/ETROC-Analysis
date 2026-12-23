#!/bin/bash
# 2026-11-30, user: "Yes, move them" (each run's bootstrap outputs to EOS after its quote). Every 10 min: for each run of
# the mac3 driver (chain_c10.sh and chain_c11.sh) whose step 13 is done (state/<run>.s13.done) and whose quote exists
# (final_<run>/quote*), tar chain/<campaign>/bootstrap_<run> into $B/tmp, copy the tar to
# /store/user/murtazas/bias_scans_2026-11/bootstrap_archive/mac3/<campaign>/bootstrap_<run>.tar, read it back and compare
# md5, and only then remove from NFS exactly the files the tar lists (rm -f per file), then its listed folders (rmdir,
# deepest first). Every member must sit under bootstrap_<run>/. Logs every run. DRY=1: one pass, print only. ONE=1: move
# at most one run, then exit.
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3 X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
B=/uscms_data/d3/murtazas/bias_scans_mac3
X=root://cmseos.fnal.gov//store/user/murtazas/bias_scans_2026-11/bootstrap_archive/mac3
L=/uscms_data/d3/murtazas/gallery/move_bootstrap_after_quote.log
log() { echo "[$(date '+%F %T')] $*" >> $L; [ -z "$DRY$ONE" ] || echo "$*"; }
while true; do
  for f in $B/chain/*/state/run*.s13.done; do
    [ -e "$f" ] || continue
    r=$(basename $f .s13.done); case $r in *_sub*) continue ;; esac
    [[ $r =~ ^run[0-9A-Za-z]+$ ]] || continue
    c=${f%/state/*}; c=${c##*/}; C=$B/chain/$c
    ls -d $C/final_$r/quote* > /dev/null 2>&1 || continue
    [ -d $C/bootstrap_$r ] && [ ! -L $C/bootstrap_$r ] || continue
    n=$(find $C/bootstrap_$r -type f | wc -l); [ $n -gt 0 ] || continue
    if [ -n "$DRY" ]; then echo "would move $c $r: $n files, $(du -sh $C/bootstrap_$r | cut -f1)"; continue; fi
    T=$B/tmp/bootstrap_${c}_$r.tar
    tar -C $C -cf $T bootstrap_$r || { log "$c $r: tar failed"; rm -f $T; continue; }
    tar -tf $T > $T.list; h=$(md5sum < $T | cut -d' ' -f1)
    m=$(grep -vc '/$' $T.list); o=$(grep -vc "^bootstrap_$r/" $T.list)
    if [ "$m" -ne "$n" ] || [ "$o" -ne 0 ]; then log "$c $r: tar holds $m files (folder $n), $o outside; not moved"; rm -f $T $T.list; continue; fi
    xrdfs root://cmseos.fnal.gov mkdir -p /store/user/murtazas/bias_scans_2026-11/bootstrap_archive/mac3/$c > /dev/null 2>&1
    xrdcp -s -f $T $X/$c/bootstrap_$r.tar || { log "$c $r: xrdcp failed; not moved"; rm -f $T $T.list; continue; }
    h2=$(xrdcp -s $X/$c/bootstrap_$r.tar - | md5sum | cut -d' ' -f1)
    if [ "$h" != "$h2" ]; then log "$c $r: md5 on EOS $h2 differs from $h; NFS copy kept"; rm -f $T $T.list; continue; fi
    (cd $C && grep -v '/$' $T.list | xargs -d '\n' rm -f -- && grep '/$' $T.list | sort -r | xargs -d '\n' rmdir --)
    log "$c $r: moved $n files (md5 $h) to $X/$c/bootstrap_$r.tar; NFS copy $( [ -e $C/bootstrap_$r ] && echo 'partly left' || echo removed)"
    rm -f $T $T.list
    [ -z "$ONE" ] || exit 0
  done
  [ -z "$DRY$ONE" ] || exit 0
  sleep 600
done
